"""
Crypto Trader Agent — Multi-Timeframe ML Pipeline
===================================================

Three-phase training + deploy:

  Phase A  Train TrendJudge4H   (4H candles  → macro regime model)
  Phase B  Train MomentumScout5M (5M candles  → micro momentum model)
  Phase C  Train MetaTrader15M   (15M candles + 4H/5M probabilities → trade model)

Deploy
  Load all 3 models. At each 15M bar: compute 4H and 5M probs → build 23-feature
  vector → MetaTrader15M decides direction → backtest engine handles sizing/risk.

Usage
-----
  # Full pipeline (download + train + backtest)
  python crypto_trader.py --mode train

  # Backtest only (models already trained)
  python crypto_trader.py --mode backtest

  # Print data summary only
  python crypto_trader.py --mode data

Options
-------
  --symbol   BTC/USDT         (default)
  --start    2022-01-01        since date for Binance download (default 2022-01-01)
  --balance  10000             starting backtest balance (default 10000)
  --mode     train|backtest|data
"""

import argparse
import csv
import json
import os
import pickle
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

try:
    import lightgbm as lgb
    _ESTIMATOR_BACKEND = "LightGBM"
except ImportError:
    from sklearn.ensemble import RandomForestClassifier
    _ESTIMATOR_BACKEND = "RandomForest (lightgbm not installed)"

# ── project imports ────────────────────────────────────────────────────────────
from data.fetcher import fetch_candles, ms_from_date
from jesse_lite.research import (
    gather_ml_data,
    train_model,
    backtest,
    compute_proba_series,
    align_probs_to_ref,
)
from strategies.TrendJudge4H    import TrendJudge4H
from strategies.MomentumScout5M import MomentumScout5M
from strategies.MetaTrader15M   import MetaTrader15M


# ── defaults ───────────────────────────────────────────────────────────────────

SYMBOL           = "BTC/USDT"
START_DATE       = (2022, 1, 1)    # (year, month, day)
STARTING_BALANCE = 10_000.0

# Warmup: how many bars to skip before gathering (indicators need history)
WARMUP_4H  = 60    # 60 × 4h = ~10 days
WARMUP_5M  = 210   # 210 × 5m = ~17.5 hours
WARMUP_15M = 210   # 210 × 15m = ~52.5 hours

# Model factory — LightGBM preferred, RandomForest fallback
def _make_estimator():
    if _ESTIMATOR_BACKEND == "LightGBM":
        return lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
            verbose=-1,          # suppress LightGBM training output
        )
    return RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=10,
        class_weight="balanced", n_jobs=-1, random_state=42,
    )

# Artifact directories
DIR_4H  = os.path.join("strategies", "TrendJudge4H")
DIR_5M  = os.path.join("strategies", "MomentumScout5M")
DIR_15M = os.path.join("strategies", "MetaTrader15M")


# ── helpers ────────────────────────────────────────────────────────────────────

def _load_artifacts(directory: str):
    """Load model, scaler, feature_names from a strategy directory."""
    with open(os.path.join(directory, "model.pkl"),         "rb") as f: model = pickle.load(f)
    with open(os.path.join(directory, "scaler.pkl"),        "rb") as f: scaler = pickle.load(f)
    with open(os.path.join(directory, "feature_names.pkl"), "rb") as f: feats = pickle.load(f)
    return model, scaler, feats


def _make_gather_config(candles: np.ndarray, warmup: int, timeframe: str, strat_cls):
    """Build the config/routes/candles dicts expected by gather_ml_data."""
    warmup_arr  = candles[:warmup]
    trading_arr = candles[warmup:]

    # Jesse expects 1-minute candles; _aggregate() is called internally.
    # We bypass aggregation by using tf_minutes=1 and passing already-aggregated bars.
    # We represent each bar as if it were a 1-minute candle — research.py will
    # aggregate groups of 1 into the same bars (no-op for tf=1m).
    sym_key = {"exchange": "Binance", "symbol": "BTC-USDT"}

    candles_dict      = {str(sym_key): {"candles": trading_arr.copy()}}
    warmup_dict       = {str(sym_key): {"candles": warmup_arr.copy()}}
    route             = {"exchange": "Binance", "symbol": "BTC-USDT",
                         "timeframe": "1m", "strategy": strat_cls}
    config            = {"starting_balance": STARTING_BALANCE}

    return config, [route], [], candles_dict, warmup_dict


def _inject_ext_data(strat_cls, aligned_probs: dict, suffix: str) -> None:
    """
    Merge aligned probability columns into strat_cls._ext_data.
    suffix = "_4h" or "_5m"
    """
    for ts, prob_row in aligned_probs.items():
        if ts not in strat_cls._ext_data:
            strat_cls._ext_data[ts] = {}
        strat_cls._ext_data[ts].update(prob_row)


def _print_header(text: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {text}")
    print(f"  [model backend: {_ESTIMATOR_BACKEND}]")
    print(f"{'=' * 60}")


# ── Phase A — TrendJudge4H ─────────────────────────────────────────────────────

def phase_a_train(candles_4h: np.ndarray) -> None:
    _print_header("Phase A — Training TrendJudge4H (4H candles)")
    print(f"  4H candles: {len(candles_4h):,}")

    TrendJudge4H.ml_mode = "gather"
    TrendJudge4H._ext_data = {}

    config, routes, data_routes, candles_d, warmup_d = _make_gather_config(
        candles_4h, WARMUP_4H, "1m", TrendJudge4H
    )
    gathered = gather_ml_data(config, routes, data_routes, candles_d, warmup_d)
    data     = gathered["data_points"]
    if not data:
        print("  [X] No data points gathered - check warmup or candle length.")
        return

    train_model(data, _make_estimator(),
                task="classification", test_ratio=0.20,
                save_to=DIR_4H, name="TrendJudge4H")
    print(f"  [OK] Artifacts saved to {DIR_4H}/")


# ── Phase B — MomentumScout5M ─────────────────────────────────────────────────

def phase_b_train(candles_5m: np.ndarray) -> None:
    _print_header("Phase B — Training MomentumScout5M (5M candles)")
    print(f"  5M candles: {len(candles_5m):,}")

    MomentumScout5M.ml_mode = "gather"
    MomentumScout5M._ext_data = {}

    config, routes, data_routes, candles_d, warmup_d = _make_gather_config(
        candles_5m, WARMUP_5M, "1m", MomentumScout5M
    )
    gathered = gather_ml_data(config, routes, data_routes, candles_d, warmup_d)
    data     = gathered["data_points"]
    if not data:
        print("  [X] No data points gathered - check warmup or candle length.")
        return

    train_model(data, _make_estimator(),
                task="classification", test_ratio=0.20,
                save_to=DIR_5M, name="MomentumScout5M")
    print(f"  [OK] Artifacts saved to {DIR_5M}/")


# ── Phase C — MetaTrader15M ───────────────────────────────────────────────────

def phase_c_train(candles_4h: np.ndarray,
                  candles_5m: np.ndarray,
                  candles_15m: np.ndarray) -> None:
    _print_header("Phase C — Training MetaTrader15M (15M meta-model)")
    print(f"  15M candles: {len(candles_15m):,}")

    # Load Phase A + B artifacts
    print("  Loading TrendJudge4H artifacts …")
    model_4h, scaler_4h, feats_4h = _load_artifacts(DIR_4H)

    print("  Loading MomentumScout5M artifacts …")
    model_5m, scaler_5m, feats_5m = _load_artifacts(DIR_5M)

    # Compute probability series for each sub-model timeframe
    print("  Computing 4H probability series …")
    probs_4h = compute_proba_series(
        candles_4h, TrendJudge4H, model_4h, scaler_4h, feats_4h, warmup=WARMUP_4H
    )
    print(f"  -> {len(probs_4h):,} 4H probability snapshots")

    print("  Computing 5M probability series …")
    probs_5m = compute_proba_series(
        candles_5m, MomentumScout5M, model_5m, scaler_5m, feats_5m, warmup=WARMUP_5M
    )
    print(f"  -> {len(probs_5m):,} 5M probability snapshots")

    # Align sub-model probs to 15M timestamps (last-completed-bar rule)
    print("  Aligning probabilities to 15M bars …")
    aligned_4h = align_probs_to_ref(probs_4h, candles_15m, "_4h")
    aligned_5m = align_probs_to_ref(probs_5m, candles_15m, "_5m")

    # Inject into MetaTrader15M._ext_data
    MetaTrader15M._ext_data = {}
    _inject_ext_data(MetaTrader15M, aligned_4h, "_4h")
    _inject_ext_data(MetaTrader15M, aligned_5m, "_5m")

    # Gather + train
    MetaTrader15M.ml_mode = "gather"

    config, routes, data_routes, candles_d, warmup_d = _make_gather_config(
        candles_15m, WARMUP_15M, "1m", MetaTrader15M
    )
    gathered = gather_ml_data(config, routes, data_routes, candles_d, warmup_d)
    data     = gathered["data_points"]
    if not data:
        print("  [X] No data points gathered - check warmup or candle length.")
        return

    train_model(data, _make_estimator(),
                task="classification", test_ratio=0.20,
                save_to=DIR_15M, name="MetaTrader15M")
    print(f"  [OK] Artifacts saved to {DIR_15M}/")


# ── Backtest ───────────────────────────────────────────────────────────────────

def run_backtest(candles_4h: np.ndarray,
                 candles_5m: np.ndarray,
                 candles_15m: np.ndarray,
                 starting_balance: float = STARTING_BALANCE,
                 save_reports: bool = True) -> dict:
    _print_header("Backtest — MetaTrader15M with 3-model MTF signals")

    # Load all 3 artifacts
    model_4h,  scaler_4h,  feats_4h  = _load_artifacts(DIR_4H)
    model_5m,  scaler_5m,  feats_5m  = _load_artifacts(DIR_5M)

    # Re-compute probability series over full candle history
    print("  Computing 4H probabilities for backtest …")
    probs_4h = compute_proba_series(
        candles_4h, TrendJudge4H, model_4h, scaler_4h, feats_4h, warmup=WARMUP_4H
    )
    print("  Computing 5M probabilities for backtest …")
    probs_5m = compute_proba_series(
        candles_5m, MomentumScout5M, model_5m, scaler_5m, feats_5m, warmup=WARMUP_5M
    )

    aligned_4h = align_probs_to_ref(probs_4h, candles_15m, "_4h")
    aligned_5m = align_probs_to_ref(probs_5m, candles_15m, "_5m")

    MetaTrader15M._ext_data = {}
    _inject_ext_data(MetaTrader15M, aligned_4h, "_4h")
    _inject_ext_data(MetaTrader15M, aligned_5m, "_5m")

    MetaTrader15M.ml_mode = "deploy"

    config, routes, data_routes, candles_d, warmup_d = _make_gather_config(
        candles_15m, WARMUP_15M, "1m", MetaTrader15M
    )
    config["starting_balance"] = starting_balance

    result = backtest(config, routes, data_routes, candles_d, warmup_d)
    _print_results(result)
    if save_reports:
        _save_reports(result)
    return result


def _save_reports(result: dict) -> None:
    """Write all CSV reports into metrics/ after a backtest run."""
    os.makedirs("metrics", exist_ok=True)
    trades = result.get("trades", [])

    if not trades:
        print("  [reports] No trades recorded — CSVs skipped.")
        return

    _report_trades(trades)
    _report_feature_importance()
    _report_monthly_pnl(trades)
    _report_win_loss_summary(trades)
    _report_equity_curve(trades)
    _report_model_quality()
    _report_rr_analysis(trades)
    _report_confidence_buckets(trades)
    _report_run_summary(result)          # append-mode — never overwrites old runs

    print("\n─── Reports saved to metrics/")
    print("  trades.csv")
    print("  feature_importance.csv")
    print("  monthly_pnl.csv")
    print("  win_loss_summary.csv")
    print("  equity_curve.csv")
    print("  model_quality.csv")
    print("  rr_analysis.csv")
    print("  confidence_buckets.csv")
    print("  run_summary.csv          ← appended (one row per run)")


def _report_trades(trades: list) -> None:
    path = os.path.join("metrics", "trades.csv")
    fields = [
        "entry_time", "exit_time", "bars_held", "direction",
        "entry_price", "exit_price", "stop_loss", "take_profit",
        "qty", "size_mult", "gross_pnl", "fee", "pnl", "result",
        "balance", "peak_balance", "drawdown_at_entry_pct",
        "prob_up_at_entry", "prob_dn_at_entry", "prob_neutral_at_entry",
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(trades)


def _report_feature_importance() -> None:
    path = os.path.join("metrics", "feature_importance.csv")
    rows = []
    model_dirs = [
        ("TrendJudge4H",    DIR_4H),
        ("MomentumScout5M", DIR_5M),
        ("MetaTrader15M",   DIR_15M),
    ]
    for model_name, directory in model_dirs:
        try:
            model, _, feats = _load_artifacts(directory)
            importances = model.feature_importances_
            ranked = sorted(zip(feats, importances), key=lambda x: -x[1])
            for rank, (feat, imp) in enumerate(ranked, 1):
                rows.append({
                    "model":          model_name,
                    "feature":        feat,
                    "importance":     round(float(imp), 6),
                    "importance_pct": round(float(imp) * 100, 4),
                    "rank":           rank,
                })
        except FileNotFoundError:
            print(f"  [reports] WARNING: artifacts not found for {model_name} — skipped.")

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "feature", "importance", "importance_pct", "rank"])
        w.writeheader()
        w.writerows(rows)


def _report_monthly_pnl(trades: list) -> None:
    path = os.path.join("metrics", "monthly_pnl.csv")
    months: dict = defaultdict(lambda: {
        "wins": 0, "losses": 0,
        "gross_profit": 0.0, "gross_loss": 0.0, "total_fees": 0.0,
    })

    for t in trades:
        dt  = datetime.strptime(t["entry_time"], "%Y-%m-%d %H:%M")
        key = (dt.year, dt.month)
        m   = months[key]
        if t["result"] == "win":
            m["wins"]         += 1
            m["gross_profit"] += t["gross_pnl"]
        else:
            m["losses"]    += 1
            m["gross_loss"] += t["gross_pnl"]   # negative value
        m["total_fees"] += t["fee"]

    rows = []
    for (year, month) in sorted(months.keys()):
        m   = months[(year, month)]
        n   = m["wins"] + m["losses"]
        net = m["gross_profit"] + m["gross_loss"] - m["total_fees"]
        pf  = (m["gross_profit"] / abs(m["gross_loss"])
               if m["gross_loss"] != 0 else float("inf"))
        rows.append({
            "year":          year,
            "month":         month,
            "n_trades":      n,
            "wins":          m["wins"],
            "losses":        m["losses"],
            "win_rate":      round(m["wins"] / n, 4) if n > 0 else 0.0,
            "gross_profit":  round(m["gross_profit"], 4),
            "gross_loss":    round(m["gross_loss"],   4),
            "total_fees":    round(m["total_fees"],   4),
            "net_pnl":       round(net, 4),
            "profit_factor": round(pf, 4) if pf != float("inf") else "inf",
        })

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "year", "month", "n_trades", "wins", "losses",
            "win_rate", "gross_profit", "gross_loss", "total_fees",
            "net_pnl", "profit_factor",
        ])
        w.writeheader()
        w.writerows(rows)


def _report_win_loss_summary(trades: list) -> None:
    path = os.path.join("metrics", "win_loss_summary.csv")
    groups: dict = {"win": [], "loss": []}
    for t in trades:
        groups[t["result"]].append(t)

    rows = []
    for result in ("win", "loss"):
        group = groups[result]
        if not group:
            continue
        pnls  = [t["pnl"]       for t in group]
        confs = [max(t["prob_up_at_entry"], t["prob_dn_at_entry"]) for t in group]
        rows.append({
            "result":               result,
            "count":                len(group),
            "avg_net_pnl":          round(sum(pnls) / len(pnls), 4),
            "max_net_pnl":          round(max(pnls), 4),
            "min_net_pnl":          round(min(pnls), 4),
            "total_net_pnl":        round(sum(pnls), 4),
            "total_fees":           round(sum(t["fee"] for t in group), 4),
            "avg_bars_held":        round(sum(t["bars_held"] for t in group) / len(group), 2),
            "avg_prob_confidence":  round(sum(confs) / len(confs), 4),
            "avg_size_mult":        round(sum(t["size_mult"] for t in group) / len(group), 4),
        })

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "result", "count", "avg_net_pnl", "max_net_pnl", "min_net_pnl",
            "total_net_pnl", "total_fees", "avg_bars_held",
            "avg_prob_confidence", "avg_size_mult",
        ])
        w.writeheader()
        w.writerows(rows)


def _report_equity_curve(trades: list) -> None:
    path = os.path.join("metrics", "equity_curve.csv")
    rows = []
    for n, t in enumerate(trades, 1):
        peak = t["peak_balance"]
        bal  = t["balance"]
        dd   = round((peak - bal) / peak * 100, 4) if peak > 0 else 0.0
        rows.append({
            "trade_n":          n,
            "timestamp":        t["exit_time"],
            "balance":          bal,
            "peak_balance":     peak,
            "drawdown_pct":     dd,
            "size_mult_active": t["size_mult"],
            "result":           t["result"],
        })

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "trade_n", "timestamp", "balance", "peak_balance",
            "drawdown_pct", "size_mult_active", "result",
        ])
        w.writeheader()
        w.writerows(rows)


def _report_model_quality() -> None:
    """Read quality.json saved by train_model() and write model_quality.csv."""
    path = os.path.join("metrics", "model_quality.csv")
    fields = ["model", "n_features", "n_train", "n_test", "accuracy", "mcc", "accuracy_pct"]
    rows = []
    for model_name, directory in [("TrendJudge4H",    DIR_4H),
                                   ("MomentumScout5M", DIR_5M),
                                   ("MetaTrader15M",   DIR_15M)]:
        q_path = os.path.join(directory, "quality.json")
        try:
            with open(q_path) as f:
                q = json.load(f)
            rows.append({
                "model":        model_name,
                "n_features":   q.get("n_features", "?"),
                "n_train":      q.get("n_train",    0),
                "n_test":       q.get("n_test",     0),
                "accuracy":     round(q.get("accuracy", 0), 4),
                "mcc":          round(q.get("mcc",      0), 4),
                "accuracy_pct": round(q.get("accuracy", 0) * 100, 2),
            })
        except FileNotFoundError:
            pass   # model not trained yet — skip silently

    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)


def _report_rr_analysis(trades: list) -> None:
    """Realized R:R ratio, fee drag, and breakeven win rate."""
    wins   = [t for t in trades if t["result"] == "win"]
    losses = [t for t in trades if t["result"] == "loss"]
    if not wins or not losses:
        return

    avg_gross_win  = sum(t["gross_pnl"] for t in wins)   / len(wins)
    avg_gross_loss = sum(t["gross_pnl"] for t in losses) / len(losses)   # negative
    avg_fee_win    = sum(t["fee"]        for t in wins)   / len(wins)
    avg_fee_loss   = sum(t["fee"]        for t in losses) / len(losses)
    avg_net_win    = sum(t["pnl"]        for t in wins)   / len(wins)
    avg_net_loss   = sum(t["pnl"]        for t in losses) / len(losses)  # negative

    realized_rr  = avg_net_win / abs(avg_net_loss) if avg_net_loss != 0 else 0.0
    breakeven_wr = (abs(avg_net_loss) / (avg_net_win + abs(avg_net_loss))
                   if (avg_net_win + abs(avg_net_loss)) > 0 else 0.0)
    total_fees   = sum(t["fee"]       for t in trades)
    total_gross  = sum(t["gross_pnl"] for t in trades)
    fee_drag_pct = total_fees / abs(total_gross) * 100 if total_gross != 0 else 0.0

    row = {
        "n_wins":          len(wins),
        "n_losses":        len(losses),
        "avg_gross_win":   round(avg_gross_win,  4),
        "avg_gross_loss":  round(avg_gross_loss, 4),
        "avg_fee_win":     round(avg_fee_win,    4),
        "avg_fee_loss":    round(avg_fee_loss,   4),
        "avg_net_win":     round(avg_net_win,    4),
        "avg_net_loss":    round(avg_net_loss,   4),
        "realized_rr":     round(realized_rr,    4),
        "breakeven_wr":    round(breakeven_wr,   4),
        "total_fees":      round(total_fees,     2),
        "fee_drag_pct":    round(fee_drag_pct,   2),
    }
    path = os.path.join("metrics", "rr_analysis.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)


def _report_confidence_buckets(trades: list) -> None:
    """Win rate and net PnL broken down by model confidence at entry."""
    edges  = [0.60, 0.65, 0.70, 0.75, 0.80, 1.01]
    labels = ["0.60-0.65", "0.65-0.70", "0.70-0.75", "0.75-0.80", "0.80+"]
    buckets = {lb: {"wins": 0, "losses": 0, "pnl": 0.0, "fees": 0.0}
               for lb in labels}

    for t in trades:
        conf = max(t["prob_up_at_entry"], t["prob_dn_at_entry"])
        for i, lb in enumerate(labels):
            if edges[i] <= conf < edges[i + 1]:
                b = buckets[lb]
                b["wins"]   += (1 if t["result"] == "win" else 0)
                b["losses"] += (0 if t["result"] == "win" else 1)
                b["pnl"]    += t["pnl"]
                b["fees"]   += t["fee"]
                break

    rows = []
    for lb in labels:
        b = buckets[lb]
        n = b["wins"] + b["losses"]
        rows.append({
            "confidence_bucket": lb,
            "n_trades":          n,
            "wins":              b["wins"],
            "losses":            b["losses"],
            "win_rate":          round(b["wins"] / n, 4) if n > 0 else 0.0,
            "net_pnl":           round(b["pnl"],  2),
            "total_fees":        round(b["fees"], 2),
        })

    path = os.path.join("metrics", "confidence_buckets.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "confidence_bucket", "n_trades", "wins", "losses",
            "win_rate", "net_pnl", "total_fees",
        ])
        w.writeheader()
        w.writerows(rows)


def _report_run_summary(result: dict) -> None:
    """
    Append one row per backtest run to run_summary.csv.
    Never overwrites — old runs are preserved for version comparison.
    """
    from strategies.MetaTrader15M import MetaTrader15M as _MT

    m      = result.get("metrics", {})
    trades = result.get("trades", [])
    wins   = [t for t in trades if t["result"] == "win"]
    losses = [t for t in trades if t["result"] == "loss"]

    avg_net_win  = sum(t["pnl"] for t in wins)   / len(wins)   if wins   else 0.0
    avg_net_loss = sum(t["pnl"] for t in losses) / len(losses) if losses else 0.0
    realized_rr  = avg_net_win / abs(avg_net_loss) if avg_net_loss != 0 else 0.0
    total_fees   = sum(t["fee"] for t in trades)

    # Read model MCC values from quality.json files
    def _read_mcc(directory):
        try:
            with open(os.path.join(directory, "quality.json")) as f:
                return json.load(f).get("mcc", None)
        except FileNotFoundError:
            return None

    row = {
        "run_time":             datetime.utcnow().strftime("%Y-%m-%d %H:%M"),
        "model_backend":        _ESTIMATOR_BACKEND,
        "confidence_threshold": _MT.ML_LONG_THRESHOLD,
        "n_trades":             m.get("total", 0),
        "win_rate":             round(m.get("win_rate", 0), 4),
        "net_pnl":              round(m.get("net_profit", 0), 2),
        "net_pct":              round(m.get("net_profit_percentage", 0), 4),
        "sharpe":               round(m.get("sharpe_ratio", 0), 4),
        "max_dd_pct":           round(m.get("max_drawdown_pct", 0), 4),
        "avg_net_win":          round(avg_net_win,  4),
        "avg_net_loss":         round(avg_net_loss, 4),
        "realized_rr":          round(realized_rr,  4),
        "total_fees":           round(total_fees,   2),
        "mcc_4h":               _read_mcc(DIR_4H),
        "mcc_5m":               _read_mcc(DIR_5M),
        "mcc_15m":              _read_mcc(DIR_15M),
    }

    path   = os.path.join("metrics", "run_summary.csv")
    fields = list(row.keys())
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        w.writerow(row)


def _print_results(result: dict) -> None:
    m = result.get("metrics", {})
    cb = "HIT" if m.get("circuit_breaker_hit") else "not triggered"

    print(f"""
─── Performance
  Total trades               {m.get('total', 0)}
  Win rate                   {m.get('win_rate', 0):.1%}
  Net profit                 ${m.get('net_profit', 0):,.2f}  ({m.get('net_profit_percentage', 0):.2f}%)
  Sharpe ratio               {m.get('sharpe_ratio', 0):.2f}
  Max drawdown               {m.get('max_drawdown_pct', 0):.2f}%

─── Risk events
  Circuit breaker            {cb}
  Bars skipped (VIX)         {m.get('vix_filtered', 0)}
  Bars paused (daily limit)  {m.get('daily_paused', 0)}
  Bars paused (consec loss)  {m.get('consec_paused', 0)}

─── Execution
  Fees                       0.26%/side  (Kraken taker)
  Slippage                   0.10%/fill  (Kraken BTC/USD)
  Position sizing            1% balance / stop_dist  (max 5%)
  Progressive sizing         ×0.5 at DD>5%  ×0.25 at DD>10%
  Entry timing               next-bar open  (look-ahead free)
""")


# ── Walk-forward helpers ───────────────────────────────────────────────────────

def _ms_from_ym(year: int, month: int) -> int:
    """Start-of-month timestamp in milliseconds (UTC)."""
    from datetime import timezone
    return int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp() * 1000)


def _ym_label(ts_ms: int) -> str:
    """Format a timestamp as 'YYYY-MM'."""
    from datetime import timezone
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).strftime("%Y-%m")


def _slice_candles(arr: np.ndarray, start_ms: int, end_ms: int) -> np.ndarray:
    """Return rows where start_ms <= timestamp < end_ms."""
    mask = (arr[:, 0] >= start_ms) & (arr[:, 0] < end_ms)
    return arr[mask]


def _prepend_warmup(arr: np.ndarray, test_start_ms: int,
                    test_end_ms: int, warmup_n: int) -> np.ndarray:
    """
    Return the last *warmup_n* bars before test_start_ms concatenated with
    the test-period bars.  The first warmup_n rows of the result will be used
    as indicator warmup by the backtest engine; only the remainder are traded.
    """
    pre  = arr[arr[:, 0] < test_start_ms][-warmup_n:]
    test = arr[(arr[:, 0] >= test_start_ms) & (arr[:, 0] < test_end_ms)]
    if len(pre) == 0 or len(test) == 0:
        return np.empty((0, 6))
    return np.vstack([pre, test])


def run_walk_forward(candles_4h: np.ndarray,
                     candles_5m: np.ndarray,
                     candles_15m: np.ndarray,
                     train_months: int = 12,
                     step_months:  int = 1,
                     starting_balance: float = STARTING_BALANCE) -> list:
    """
    Rolling walk-forward: train on *train_months* of data, test on the next
    *step_months*, slide forward, repeat.

    Each fold:
      1. Trains all 3 models on the training slice.
      2. Runs a backtest on the test slice (with warmup prefix for indicators).
      3. Prints a one-line fold summary.

    Results saved to metrics/walk_forward.csv.
    """
    from datetime import timezone

    _print_header(f"Walk-Forward  (train={train_months}mo  step={step_months}mo)")

    # Build sorted list of month-start timestamps from the 15M candle range
    dt_first = datetime.fromtimestamp(float(candles_15m[0,  0]) / 1000, tz=timezone.utc)
    dt_last  = datetime.fromtimestamp(float(candles_15m[-1, 0]) / 1000, tz=timezone.utc)

    month_starts = []
    y, m = dt_first.year, dt_first.month
    while (y, m) <= (dt_last.year, dt_last.month):
        month_starts.append(_ms_from_ym(y, m))
        m += 1
        if m > 12:
            m, y = 1, y + 1

    n_months = len(month_starts)
    need     = train_months + step_months + 1
    if n_months < need:
        print(f"  [X] Need {need} months of data, have {n_months}. "
              f"Re-run with an earlier --start date.")
        return []

    fold_results = []
    fold = 0

    for i in range(0, n_months - train_months, step_months):
        if i + train_months >= n_months:
            break

        tr_start_ms = month_starts[i]
        tr_end_ms   = month_starts[i + train_months]
        te_end_idx  = i + train_months + step_months
        te_end_ms   = (month_starts[te_end_idx]
                       if te_end_idx < n_months
                       else int(candles_15m[-1, 0]) + 1)

        fold += 1
        print(f"\n{'─' * 60}")
        print(f"  Fold {fold}  |  train {_ym_label(tr_start_ms)} → {_ym_label(tr_end_ms)}"
              f"  |  test {_ym_label(tr_end_ms)}")
        print(f"{'─' * 60}")

        # ── slice training candles ────────────────────────────────────────────
        tr_4h  = _slice_candles(candles_4h,  tr_start_ms, tr_end_ms)
        tr_5m  = _slice_candles(candles_5m,  tr_start_ms, tr_end_ms)
        tr_15m = _slice_candles(candles_15m, tr_start_ms, tr_end_ms)

        min_bars = WARMUP_15M + 100
        if len(tr_15m) < min_bars:
            print(f"  [skip] Training slice too small "
                  f"({len(tr_15m)} 15M bars < {min_bars} required).")
            continue

        # ── train all 3 phases on this window ────────────────────────────────
        phase_a_train(tr_4h)
        phase_b_train(tr_5m)
        phase_c_train(tr_4h, tr_5m, tr_15m)

        # ── build test arrays with warmup prefix ──────────────────────────────
        bt_4h  = _prepend_warmup(candles_4h,  tr_end_ms, te_end_ms, WARMUP_4H)
        bt_5m  = _prepend_warmup(candles_5m,  tr_end_ms, te_end_ms, WARMUP_5M)
        bt_15m = _prepend_warmup(candles_15m, tr_end_ms, te_end_ms, WARMUP_15M)

        test_bars = len(bt_15m) - WARMUP_15M
        if test_bars < 10:
            print(f"  [skip] Test slice too small ({test_bars} trading bars).")
            continue

        # ── backtest on test period (no CSV reports per fold) ─────────────────
        result = run_backtest(bt_4h, bt_5m, bt_15m,
                              starting_balance=starting_balance,
                              save_reports=False)
        mets = result.get("metrics", {})

        fold_results.append({
            "fold":        fold,
            "train_start": _ym_label(tr_start_ms),
            "train_end":   _ym_label(tr_end_ms),
            "test_month":  _ym_label(tr_end_ms),
            "test_bars":   test_bars,
            "n_trades":    mets.get("total", 0),
            "win_rate":    round(mets.get("win_rate", 0), 4),
            "net_pnl":     round(mets.get("net_profit", 0), 2),
            "net_pct":     round(mets.get("net_profit_percentage", 0), 4),
            "sharpe":      round(mets.get("sharpe_ratio", 0), 4),
            "max_dd_pct":  round(mets.get("max_drawdown_pct", 0), 4),
            "circuit_hit": int(mets.get("circuit_breaker_hit", False)),
        })

        pnl_sign = "+" if mets.get("net_profit", 0) >= 0 else ""
        print(f"  -> trades={mets.get('total', 0):>3}  "
              f"win={mets.get('win_rate', 0):.1%}  "
              f"pnl=${pnl_sign}{mets.get('net_profit', 0):.2f}  "
              f"sharpe={mets.get('sharpe_ratio', 0):.2f}")

    _save_walk_forward_report(fold_results)
    _print_walk_forward_summary(fold_results)
    return fold_results


def _save_walk_forward_report(fold_results: list) -> None:
    if not fold_results:
        return
    os.makedirs("metrics", exist_ok=True)
    path   = os.path.join("metrics", "walk_forward.csv")
    fields = ["fold", "train_start", "train_end", "test_month", "test_bars",
              "n_trades", "win_rate", "net_pnl", "net_pct",
              "sharpe", "max_dd_pct", "circuit_hit"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(fold_results)
    print(f"\n  Walk-forward report → metrics/walk_forward.csv")


def _print_walk_forward_summary(fold_results: list) -> None:
    if not fold_results:
        return
    n          = len(fold_results)
    profitable = sum(1 for r in fold_results if r["net_pnl"] > 0)
    avg_pnl    = sum(r["net_pnl"]   for r in fold_results) / n
    avg_wr     = sum(r["win_rate"]  for r in fold_results) / n
    avg_sharpe = sum(r["sharpe"]    for r in fold_results) / n
    avg_dd     = sum(r["max_dd_pct"] for r in fold_results) / n
    sign       = "+" if avg_pnl >= 0 else ""
    print(f"""
─── Walk-Forward Summary  ({n} folds)
  Profitable folds           {profitable}/{n}  ({profitable/n:.0%})
  Avg monthly net PnL        ${sign}{avg_pnl:.2f}
  Avg win rate               {avg_wr:.1%}
  Avg Sharpe                 {avg_sharpe:.2f}
  Avg max drawdown           {avg_dd:.2f}%
""")


# ── Data download ──────────────────────────────────────────────────────────────

def download_data(symbol: str, since_ms: int, refresh: bool = False) -> tuple:
    """
    Load 4H, 5M, 15M candles — from disk cache if available, else from Binance.

    On the first run each timeframe is downloaded and saved to data/cache/.
    Every subsequent run reads from cache in milliseconds.
    Pass refresh=True to force a fresh download (e.g. to extend history).
    """
    try:
        import ccxt
    except ImportError:
        sys.exit("ccxt not installed — run: pip install ccxt")

    exchange = ccxt.binance({"enableRateLimit": True})

    since_date = datetime.fromtimestamp(since_ms / 1000, tz=timezone.utc).date()
    _print_header(f"Loading {symbol} candles  (since {since_date})")

    print("  [4H]  …")
    candles_4h = fetch_candles(symbol, "4h", since_ms, exchange=exchange, refresh=refresh)

    print("  [15M] …")
    candles_15m = fetch_candles(symbol, "15m", since_ms, exchange=exchange, refresh=refresh)

    print("  [5M]  …")
    candles_5m = fetch_candles(symbol, "5m", since_ms, exchange=exchange, refresh=refresh)

    return candles_4h, candles_5m, candles_15m


# ── CLI entry point ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Crypto Trader Agent — MTF ML Pipeline")
    parser.add_argument("--symbol",  default=SYMBOL,
                        help="Binance pair, e.g. BTC/USDT (default: BTC/USDT)")
    parser.add_argument("--start",   default="2022-01-01",
                        help="Download start date YYYY-MM-DD (default: 2022-01-01)")
    parser.add_argument("--balance", type=float, default=STARTING_BALANCE,
                        help="Starting balance for backtest (default: 10000)")
    parser.add_argument("--mode",    choices=["train", "backtest", "data", "walk-forward"],
                        default="train",
                        help="train=full pipeline, backtest=deploy only, "
                             "data=download summary, walk-forward=rolling retrain+test")
    parser.add_argument("--train-months", type=int, default=12,
                        help="Walk-forward: months of training data per fold (default: 12)")
    parser.add_argument("--step-months",  type=int, default=1,
                        help="Walk-forward: months to advance each fold (default: 1)")
    parser.add_argument("--refresh-cache", action="store_true",
                        help="Ignore disk cache and re-download from Binance")
    args = parser.parse_args()

    y, m, d   = [int(x) for x in args.start.split("-")]
    since_ms  = ms_from_date(y, m, d)

    candles_4h, candles_5m, candles_15m = download_data(
        args.symbol, since_ms, refresh=args.refresh_cache
    )

    if args.mode == "data":
        print(f"\n  4H bars  : {len(candles_4h):,}")
        print(f"  5M bars  : {len(candles_5m):,}")
        print(f"  15M bars : {len(candles_15m):,}")
        return

    if args.mode == "walk-forward":
        run_walk_forward(candles_4h, candles_5m, candles_15m,
                         train_months=args.train_months,
                         step_months=args.step_months,
                         starting_balance=args.balance)
        return

    if args.mode == "train":
        phase_a_train(candles_4h)
        phase_b_train(candles_5m)
        phase_c_train(candles_4h, candles_5m, candles_15m)

    run_backtest(candles_4h, candles_5m, candles_15m, starting_balance=args.balance)


if __name__ == "__main__":
    main()
