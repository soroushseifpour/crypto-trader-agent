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
import os
import pickle
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
from sklearn.ensemble import RandomForestClassifier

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

# Forest hyperparameters
RF_PARAMS = dict(n_estimators=300, max_depth=6, min_samples_leaf=10,
                 class_weight="balanced", n_jobs=-1, random_state=42)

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

    train_model(data, RandomForestClassifier(**RF_PARAMS),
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

    train_model(data, RandomForestClassifier(**RF_PARAMS),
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

    train_model(data, RandomForestClassifier(**RF_PARAMS),
                task="classification", test_ratio=0.20,
                save_to=DIR_15M, name="MetaTrader15M")
    print(f"  [OK] Artifacts saved to {DIR_15M}/")


# ── Backtest ───────────────────────────────────────────────────────────────────

def run_backtest(candles_4h: np.ndarray,
                 candles_5m: np.ndarray,
                 candles_15m: np.ndarray,
                 starting_balance: float = STARTING_BALANCE) -> dict:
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
    _save_reports(result)
    return result


def _save_reports(result: dict) -> None:
    """Write all 5 CSV reports into metrics/ after a backtest run."""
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

    print("\n─── Reports saved to metrics/")
    print("  trades.csv")
    print("  feature_importance.csv")
    print("  monthly_pnl.csv")
    print("  win_loss_summary.csv")
    print("  equity_curve.csv")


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
  Fees                       0.10%/side
  Slippage                   0.05%/fill
  Position sizing            1% balance / stop_dist  (max 5%)
  Progressive sizing         ×0.5 at DD>5%  ×0.25 at DD>10%
  Entry timing               next-bar open  (look-ahead free)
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
    parser.add_argument("--mode",    choices=["train", "backtest", "data"],
                        default="train",
                        help="train=full pipeline, backtest=deploy only, data=download summary")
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

    if args.mode == "train":
        phase_a_train(candles_4h)
        phase_b_train(candles_5m)
        phase_c_train(candles_4h, candles_5m, candles_15m)

    run_backtest(candles_4h, candles_5m, candles_15m, starting_balance=args.balance)


if __name__ == "__main__":
    main()
