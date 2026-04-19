"""
Jesse-compatible research helpers:
  candles_from_close_prices  — build synthetic OHLCV candles
  gather_ml_data             — run strategy in gather mode, collect data points
  train_model                — chronological train/test split, fit, save artefacts
  backtest                   — run strategy in deploy mode, return metrics
  compute_proba_series       — run a trained model over every bar of a candle array
  align_probs_to_ref         — map sub-model probabilities to a reference timeframe

Candle column layout (Jesse format):
  [0] timestamp (ms)   [1] open   [2] close   [3] high   [4] low   [5] volume
"""

import bisect
import json
import os
import pickle
from datetime import date as _date, datetime as _datetime

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, matthews_corrcoef
from jesse_lite.strategies import predict_proba_stable

# ── Backtest execution parameters ─────────────────────────────────────────────
# Kraken spot fees (0–$10k 30-day volume tier, XBT/USD pair).
# Taker: 0.26%  Maker: 0.16%  — using taker as the conservative default.
# Slippage bumped to 0.10% to reflect Kraken's thinner BTC/USD order book
# vs Binance's BTC/USDT book.

FEE_PCT    = 0.0026   # 0.26% per side — Kraken taker fee (lowest volume tier)
SLIPPAGE   = 0.001    # 0.10% slippage on fill — Kraken BTC/USD conservative estimate

# ── Risk management parameters ────────────────────────────────────────────────

# Layer 1 — Position level
RISK_PCT         = 0.01    # risk 1% of balance per trade (fixed-fraction)
MAX_POS_SIZE_PCT = 0.05    # hard cap: never risk more than 5% of balance per trade

# Layer 2 — Session level
CONSEC_LOSS_PAUSE = 3      # pause signal generation after N consecutive losses
PAUSE_BARS        = 2      # how many bars to skip after the pause triggers
DAILY_LOSS_LIMIT  = 0.03   # halt new entries for the day if daily loss >= 3%

# Layer 3 — Portfolio level
MAX_DD_PCT = 0.15          # circuit breaker: halt if equity drops 15% from peak
# Progressive sizing thresholds: (drawdown_threshold, size_multiplier)
PROG_SIZE = [(0.05, 1.0), (0.10, 0.5), (0.15, 0.25)]
VIX_FILTER = 35.0          # skip new entries when VIX > 35 (extreme fear regime)


# ── candle helpers ────────────────────────────────────────────────────────────

def candles_from_close_prices(close_prices: list) -> np.ndarray:
    """
    Create synthetic 1-minute OHLCV candles from a list of close prices.

    Open  = previous close (or close itself for bar 0).
    High  = max(open, close).
    Low   = min(open, close).
    Volume = 1.
    Timestamps start at 2020-01-01 00:00:00 UTC.
    """
    n       = len(close_prices)
    base_ts = 1_577_836_800_000   # 2020-01-01 00:00:00 UTC in ms
    out     = np.empty((n, 6), dtype=float)
    for i, close in enumerate(close_prices):
        open_p = close_prices[i - 1] if i > 0 else close
        out[i] = [
            base_ts + i * 60_000,   # timestamp
            open_p,                  # open
            close,                   # close  (column 2)
            max(open_p, close),      # high   (column 3)
            min(open_p, close),      # low    (column 4)
            1.0,                     # volume
        ]
    return out


def _aggregate(candles_1m: np.ndarray, tf_minutes: int) -> np.ndarray:
    """
    Aggregate 1-minute candles into *tf_minutes*-minute candles.
    Any trailing incomplete group is discarded.
    """
    if tf_minutes == 1:
        return candles_1m.copy()
    n      = len(candles_1m)
    groups = n // tf_minutes
    out    = np.empty((groups, 6), dtype=float)
    for g in range(groups):
        s, e   = g * tf_minutes, (g + 1) * tf_minutes
        chunk  = candles_1m[s:e]
        out[g] = [
            chunk[0,  0],          # timestamp of first 1m bar
            chunk[0,  1],          # open
            chunk[-1, 2],          # close of last 1m bar
            chunk[:,  3].max(),    # high
            chunk[:,  4].min(),    # low
            chunk[:,  5].sum(),    # volume
        ]
    return out


def _tf_minutes(tf_str: str) -> int:
    """Parse '15m' → 15,  '1h' → 60,  '4h' → 240."""
    if tf_str.endswith("m"):
        return int(tf_str[:-1])
    if tf_str.endswith("h"):
        return int(tf_str[:-1]) * 60
    raise ValueError(f"Unrecognised timeframe: {tf_str!r}")


def _unpack_candles(candle_dict: dict) -> np.ndarray:
    """Return the candle array from the single-entry candle dict."""
    return list(candle_dict.values())[0]["candles"]


# ── gather ────────────────────────────────────────────────────────────────────

def gather_ml_data(config, routes, data_routes,
                   candles, warmup_candles,
                   csv_path=None, verbose: bool = True) -> dict:
    """
    Run the strategy in gather mode and collect triple-barrier data points.

    Returns {"data_points": [list of feature-dicts with a 'label' key]}.
    """
    route   = routes[0]
    tf_min  = _tf_minutes(route["timeframe"])
    strat_cls = route["strategy"]

    # Combine warmup + trading 1m candles, then aggregate to trading TF
    warmup_arr  = _unpack_candles(warmup_candles)
    trading_arr = _unpack_candles(candles)
    all_1m      = np.vstack([warmup_arr, trading_arr])
    all_tf      = _aggregate(all_1m, tf_min)

    warmup_tf = len(warmup_arr) // tf_min   # warmup bars in trading TF

    if verbose:
        trading_tf = len(all_tf) - warmup_tf
        print(f"  [gather] {len(all_tf):,} {route['timeframe']} bars  "
              f"({warmup_tf} warmup + {trading_tf} trading)")

    strategy = strat_cls()
    strategy._data_points = []

    for i in range(warmup_tf, len(all_tf)):
        strategy.candles = all_tf[: i + 1]
        strategy.index   = i - warmup_tf
        strategy.before()

    data_points = strategy._data_points
    if verbose:
        print(f"  [gather] Collected {len(data_points):,} data points.")

    return {"data_points": data_points}


# ── train ─────────────────────────────────────────────────────────────────────

def train_model(data, estimator, task: str,
                test_ratio: float, save_to: str,
                verbose: bool = True, name: str = "model") -> dict:
    """
    Chronological train/test split, fit *estimator*, save artefacts.

    Saved files in *save_to*/:
      model.pkl          — fitted estimator
      scaler.pkl         — fitted StandardScaler
      feature_names.pkl  — sorted list of feature names

    Returns {"metrics": {"accuracy": float, "mcc": float}}.
    """
    # Sort chronologically and extract features / labels
    data         = sorted(data, key=lambda d: d["time"])
    feat_names   = sorted(k for k in data[0] if k not in ("time", "label"))
    X            = np.array([[dp[f] for f in feat_names] for dp in data])
    y            = np.array([dp["label"] for dp in data])

    split   = int(len(X) * (1.0 - test_ratio))
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    scaler  = StandardScaler()
    X_tr    = scaler.fit_transform(X_tr)
    X_tr    = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
    X_te    = scaler.transform(X_te)
    X_te    = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)

    estimator.fit(X_tr, y_tr)
    y_pred  = estimator.predict(X_te)
    acc     = float(accuracy_score(y_te, y_pred))
    mcc     = float(matthews_corrcoef(y_te, y_pred))

    if verbose:
        print(f"\n  [train] Samples : {len(X):,}  "
              f"(train {split:,}  /  test {len(X) - split:,})")
        print(f"  [train] Classes : {sorted(set(y.tolist()))}")
        print(f"  [train] Accuracy: {acc:.1%}   MCC: {mcc:.3f}")

    os.makedirs(save_to, exist_ok=True)
    with open(os.path.join(save_to, "model.pkl"),         "wb") as f: pickle.dump(estimator,  f)
    with open(os.path.join(save_to, "scaler.pkl"),        "wb") as f: pickle.dump(scaler,     f)
    with open(os.path.join(save_to, "feature_names.pkl"), "wb") as f: pickle.dump(feat_names, f)

    # Save quality metrics so reports can read them without re-running inference
    quality = {
        "name":     name,
        "accuracy": acc,
        "mcc":      mcc,
        "n_train":  split,
        "n_test":   len(X) - split,
        "n_features": len(feat_names),
        "classes":  sorted(set(y.tolist())),
    }
    with open(os.path.join(save_to, "quality.json"), "w") as f:
        json.dump(quality, f, indent=2)

    if verbose:
        print(f"  [train] Artefacts saved → '{save_to}/'")

    return {"metrics": {"accuracy": acc, "mcc": mcc}}


# ── backtest ──────────────────────────────────────────────────────────────────

def backtest(config, routes, data_routes,
             candles, warmup_candles,
             generate_logs:    bool  = False,
             fee_pct:          float = FEE_PCT,
             slippage:         float = SLIPPAGE,
             risk_pct:         float = RISK_PCT,
             max_pos_size_pct: float = MAX_POS_SIZE_PCT,
             consec_loss_pause: int  = CONSEC_LOSS_PAUSE,
             pause_bars:        int  = PAUSE_BARS,
             daily_loss_limit: float = DAILY_LOSS_LIMIT,
             max_dd_pct:       float = MAX_DD_PCT,
             vix_filter:       float = VIX_FILTER) -> dict:
    """
    Run strategy in deploy mode and return a performance metrics dict.

    The strategy's ml_mode must already be patched to 'deploy' by the caller
    (triple_barrier.py does this via TripleBarrierTest.ml_mode = "deploy").

    Risk management layers
    ──────────────────────
    Layer 1 — Position level
      • Look-ahead fix    signal at bar N close → fill at bar N+1 open
      • Fees + slippage   fee_pct per side; slippage on fill direction
      • Fixed-fraction    qty = (balance × risk_pct) / stop_distance
      • Position size cap qty further capped at max_pos_size_pct × balance / fill_price

    Layer 2 — Session level
      • Consecutive loss pause   after consec_loss_pause losses in a row,
                                 skip the next pause_bars signals
      • Daily loss limit         if balance falls daily_loss_limit below the
                                 day's opening balance, skip entries for that day

    Layer 3 — Portfolio level
      • Progressive sizing       size_multiplier scales down with drawdown:
                                   dd < 5%  → ×1.0  (normal)
                                   dd < 10% → ×0.5  (half)
                                   dd < 15% → ×0.25 (quarter)
      • Circuit breaker          halt all trading if dd >= max_dd_pct (15%)
      • VIX filter               skip new entries when VIX > vix_filter (35)

    Returned dict shape:
      {
        "metrics": {
          "total", "win_rate", "net_profit", "net_profit_percentage",
          "sharpe_ratio", "max_drawdown_pct", "circuit_breaker_hit",
          "vix_filtered", "daily_paused", "consec_paused",
        },
        "trades": list[dict],
      }
    """
    route     = routes[0]
    tf_min    = _tf_minutes(route["timeframe"])
    strat_cls = route["strategy"] if isinstance(route["strategy"], type) else type(route["strategy"])

    warmup_arr  = _unpack_candles(warmup_candles)
    trading_arr = _unpack_candles(candles)
    all_1m      = np.vstack([warmup_arr, trading_arr])
    all_tf      = _aggregate(all_1m, tf_min)

    warmup_tf       = len(warmup_arr) // tf_min
    initial_balance = float(config["starting_balance"])
    balance         = initial_balance
    peak_balance    = initial_balance
    max_dd          = 0.0

    # ── state: layer 2 ───────────────────────────────────────────────────────
    consecutive_losses = 0
    pause_remaining    = 0
    current_day        = None
    day_start_balance  = initial_balance
    day_paused         = False

    # ── event counters (for reporting) ───────────────────────────────────────
    circuit_hit   = False
    n_vix_filter  = 0    # bars skipped due to high VIX
    n_daily_pause = 0    # bars paused due to daily loss
    n_consec_pause= 0    # bars paused due to consecutive losses

    strategy      = strat_cls()
    trades        = []
    trade_log     = []
    position      = None
    pending_order = None

    for i in range(warmup_tf, len(all_tf)):
        bar    = all_tf[i]
        open_p = float(bar[1])
        hi     = float(bar[3])
        lo     = float(bar[4])
        bar_ts = int(bar[0])

        # ── daily tracking (Layer 2) ──────────────────────────────────────────
        bar_date = _date.fromtimestamp(bar_ts / 1000)
        if bar_date != current_day:
            current_day       = bar_date
            day_start_balance = balance
            day_paused        = False

        # ── progressive sizing multiplier (Layer 3) ───────────────────────────
        dd_now = (peak_balance - balance) / peak_balance if peak_balance > 0 else 0.0
        if   dd_now < 0.05: size_mult = 1.00
        elif dd_now < 0.10: size_mult = 0.50
        else:               size_mult = 0.25   # circuit breaker catches >= 0.15

        # ── 1. Fill pending order at this bar's OPEN (look-ahead fix) ─────────
        if pending_order is not None and position is None:
            slip_mult = (1.0 + slippage) if pending_order["dir"] == "long" else (1.0 - slippage)
            fill      = open_p * slip_mult
            dist      = pending_order["dist"]

            if dist > 1e-9 and fill > 0:
                # Fixed-fraction sizing with progressive multiplier (Layer 1 + 3)
                qty = (balance * risk_pct * size_mult) / dist

                # Hard cap: never put more than max_pos_size_pct of balance at risk (Layer 1)
                qty = min(qty, (balance * max_pos_size_pct) / fill)

                if pending_order["dir"] == "long":
                    stop, target = fill - dist, fill + dist
                else:
                    stop, target = fill + dist, fill - dist

                if qty > 1e-9:
                    position = {
                        "dir":           pending_order["dir"],
                        "entry":         fill,
                        "stop":          stop,
                        "target":        target,
                        "qty":           qty,
                        "entry_ts":      bar_ts,
                        "entry_bar_idx": i,
                        "dd_at_entry":   dd_now,
                        "prob_up":       pending_order.get("prob_up",      1/3),
                        "prob_dn":       pending_order.get("prob_dn",      1/3),
                        "prob_neutral":  pending_order.get("prob_neutral", 1/3),
                    }

            pending_order = None

        # ── 2. Check open position against this bar's high/low ────────────────
        if position is not None:
            closed     = False
            exit_price = 0.0

            if position["dir"] == "long":
                if lo <= position["stop"]:
                    exit_price = position["stop"]   * (1.0 - slippage)
                    closed     = True
                elif hi >= position["target"]:
                    exit_price = position["target"] * (1.0 - slippage)
                    closed     = True
            else:
                if hi >= position["stop"]:
                    exit_price = position["stop"]   * (1.0 + slippage)
                    closed     = True
                elif lo <= position["target"]:
                    exit_price = position["target"] * (1.0 + slippage)
                    closed     = True

            if closed:
                qty = position["qty"]
                gross_pnl = ((exit_price - position["entry"]) * qty
                             if position["dir"] == "long"
                             else (position["entry"] - exit_price) * qty)
                fee = (position["entry"] + exit_price) * qty * fee_pct
                pnl = gross_pnl - fee

                balance += pnl
                peak_balance = max(peak_balance, balance)
                trades.append(pnl)
                trade_log.append({
                    "entry_time":             _datetime.utcfromtimestamp(position["entry_ts"] / 1000).strftime("%Y-%m-%d %H:%M"),
                    "exit_time":              _datetime.utcfromtimestamp(bar_ts / 1000).strftime("%Y-%m-%d %H:%M"),
                    "bars_held":              i - position["entry_bar_idx"],
                    "direction":              position["dir"],
                    "entry_price":            round(position["entry"],         4),
                    "exit_price":             round(exit_price,                4),
                    "stop_loss":              round(position["stop"],          4),
                    "take_profit":            round(position["target"],        4),
                    "qty":                    round(qty,                       6),
                    "size_mult":              round(size_mult,                 2),
                    "gross_pnl":              round(gross_pnl,                 4),
                    "fee":                    round(fee,                        4),
                    "pnl":                    round(pnl,                        4),
                    "result":                 "win" if pnl > 0 else "loss",
                    "balance":                round(balance,                    2),
                    "peak_balance":           round(peak_balance,               2),
                    "drawdown_at_entry_pct":  round(position["dd_at_entry"] * 100, 4),
                    "prob_up_at_entry":       round(position["prob_up"],       4),
                    "prob_dn_at_entry":       round(position["prob_dn"],       4),
                    "prob_neutral_at_entry":  round(position["prob_neutral"],  4),
                })
                position = None

                # Layer 2: consecutive loss tracking
                if pnl <= 0:
                    consecutive_losses += 1
                    if consecutive_losses >= consec_loss_pause:
                        pause_remaining    = pause_bars
                        consecutive_losses = 0
                        print(f"  ⚠  {consec_loss_pause} consecutive losses — "
                              f"pausing {pause_bars} signals.")
                else:
                    consecutive_losses = 0

                # Layer 2: daily loss limit check
                day_loss_pct = (day_start_balance - balance) / day_start_balance
                if day_loss_pct >= daily_loss_limit:
                    day_paused = True
                    print(f"  ⚠  Daily loss limit hit ({day_loss_pct:.1%}) — "
                          f"no new entries today.")

        # ── 3. Portfolio circuit breaker + peak tracking (Layer 3) ───────────
        peak_balance = max(peak_balance, balance)
        dd = (peak_balance - balance) / peak_balance
        max_dd = max(max_dd, dd)
        if dd >= max_dd_pct:
            circuit_hit = True
            print(f"\n  ⚠  Circuit breaker: equity dropped {dd:.1%} from peak "
                  f"(limit {max_dd_pct:.0%}) — halting.")
            break

        # ── 4. Update strategy candles ────────────────────────────────────────
        strategy.candles = all_tf[: i + 1]
        strategy.index   = i - warmup_tf

        # ── 5. Generate new signal (fires at this close, fills next open) ─────
        if position is None and pending_order is None:

            # Layer 2: session-level gates
            if pause_remaining > 0:
                pause_remaining -= 1
                n_consec_pause  += 1
                continue
            if day_paused:
                n_daily_pause += 1
                continue

            # Layer 3: VIX filter
            ext     = getattr(strat_cls, "_ext_data", {}).get(bar_ts, {})
            vix_now = float(ext.get("vix", 20.0))
            if vix_now > vix_filter:
                n_vix_filter += 1
                continue

            strategy._buy         = None
            strategy._sell        = None
            strategy._stop_loss   = None
            strategy._take_profit = None

            probs            = strategy.ml_predict_proba()
            sig_prob_up      = probs.get( 1, 1/3)
            sig_prob_dn      = probs.get(-1, 1/3)
            sig_prob_neutral = probs.get( 0, 1/3)

            if strategy.should_long():
                strategy.go_long()
                b, sl = strategy._buy, strategy._stop_loss
                if b and sl:
                    dist = abs(b[1] - sl[1])
                    pending_order = {"dir": "long",  "dist": dist,
                                     "prob_up": sig_prob_up, "prob_dn": sig_prob_dn,
                                     "prob_neutral": sig_prob_neutral}

            elif strategy.should_short():
                strategy.go_short()
                s, sl = strategy._sell, strategy._stop_loss
                if s and sl:
                    dist = abs(s[1] - sl[1])
                    pending_order = {"dir": "short", "dist": dist,
                                     "prob_up": sig_prob_up, "prob_dn": sig_prob_dn,
                                     "prob_neutral": sig_prob_neutral}

    # ── metrics ───────────────────────────────────────────────────────────────
    total = len(trades)
    if total == 0:
        return {"metrics": {"total": 0, "win_rate": 0.0,
                             "net_profit": 0.0, "net_profit_percentage": 0.0,
                             "sharpe_ratio": 0.0, "max_drawdown_pct": 0.0,
                             "circuit_breaker_hit": circuit_hit,
                             "vix_filtered": n_vix_filter,
                             "daily_paused": n_daily_pause,
                             "consec_paused": n_consec_pause},
                "trades": []}

    wins       = sum(1 for p in trades if p > 0)
    net_profit = balance - initial_balance
    net_pct    = net_profit / initial_balance * 100.0
    arr        = np.array(trades) / initial_balance
    sharpe     = float(np.mean(arr) / (np.std(arr) + 1e-12) * np.sqrt(252)) if total > 1 else 0.0

    return {
        "metrics": {
            "total":                 total,
            "win_rate":              wins / total,
            "net_profit":            net_profit,
            "net_profit_percentage": net_pct,
            "sharpe_ratio":          sharpe,
            "max_drawdown_pct":      max_dd * 100.0,
            "circuit_breaker_hit":   circuit_hit,
            "vix_filtered":          n_vix_filter,
            "daily_paused":          n_daily_pause,
            "consec_paused":         n_consec_pause,
        },
        "trades": trade_log,
    }


# ── walk-forward validation ───────────────────────────────────────────────────

def walk_forward_validate(data, estimator_factory,
                          train_ratio: float = 0.60,
                          test_ratio:  float = 0.20,
                          step_ratio:  float = 0.10,
                          verbose: bool = True) -> list:
    """
    Rolling walk-forward validation — the only honest way to evaluate a
    time-series model.  A single train/test split tells you how the model
    performed on one lucky slice; walk-forward tells you how it performs
    on every successive out-of-sample slice.

    Window layout (fractions of total samples N):
      Train : train_ratio × N   (slides forward by step_ratio × N each fold)
      Test  : test_ratio  × N   (immediately after the train window)
      Step  : step_ratio  × N   (how far the window moves each iteration)

    Example with N=1000, train=0.60, test=0.20, step=0.10:
      Fold 1: train [0..600),   test [600..800)
      Fold 2: train [100..700), test [700..900)
      Fold 3: train [200..800), test [800..1000)

    Parameters
    ----------
    data              : list of feature dicts (same format as train_model)
    estimator_factory : callable → fresh unfitted estimator (called each fold)
    train_ratio       : fraction of N for each training window
    test_ratio        : fraction of N for each test window
    step_ratio        : how far to slide the window each fold
    verbose           : print per-fold and summary metrics

    Returns
    -------
    list of dicts, one per fold:
      {"fold": int, "train_start": int, "train_end": int,
       "test_start": int, "test_end": int,
       "train_size": int, "test_size": int,
       "accuracy": float, "mcc": float}
    """
    data       = sorted(data, key=lambda d: d["time"])
    N          = len(data)
    feat_names = sorted(k for k in data[0] if k not in ("time", "label"))
    X          = np.array([[dp[f] for f in feat_names] for dp in data])
    y          = np.array([dp["label"] for dp in data])

    train_n = max(1, int(N * train_ratio))
    test_n  = max(1, int(N * test_ratio))
    step_n  = max(1, int(N * step_ratio))

    if train_n + test_n > N:
        raise ValueError(
            f"train_ratio ({train_ratio}) + test_ratio ({test_ratio}) "
            f"exceeds 1.0 for N={N} samples."
        )

    results = []
    fold    = 0
    start   = 0

    while start + train_n + test_n <= N:
        fold += 1
        tr_s, tr_e = start,           start + train_n
        te_s, te_e = start + train_n, start + train_n + test_n

        X_tr, y_tr = X[tr_s:tr_e], y[tr_s:tr_e]
        X_te, y_te = X[te_s:te_e], y[te_s:te_e]

        # Skip folds where the test set has fewer than 2 unique classes
        if len(set(y_te.tolist())) < 2:
            start += step_n
            continue

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_tr_s = np.nan_to_num(X_tr_s, nan=0.0, posinf=0.0, neginf=0.0)
        X_te_s = scaler.transform(X_te)
        X_te_s = np.nan_to_num(X_te_s, nan=0.0, posinf=0.0, neginf=0.0)

        est = estimator_factory()
        est.fit(X_tr_s, y_tr)
        y_pred = est.predict(X_te_s)

        acc = float(accuracy_score(y_te, y_pred))
        mcc = float(matthews_corrcoef(y_te, y_pred))

        result = {
            "fold":        fold,
            "train_start": tr_s, "train_end": tr_e,
            "test_start":  te_s, "test_end":  te_e,
            "train_size":  tr_e - tr_s,
            "test_size":   te_e - te_s,
            "accuracy":    acc,
            "mcc":         mcc,
        }
        results.append(result)

        if verbose:
            print(f"  Fold {fold:>2}  "
                  f"train [{tr_s:>5}–{tr_e:<5})  "
                  f"test [{te_s:>5}–{te_e:<5})  "
                  f"acc {acc:.1%}  MCC {mcc:.3f}")

        start += step_n

    if not results:
        if verbose:
            print("  [walk-forward] Not enough data for even one fold.")
        return results

    avg_acc = float(np.mean([r["accuracy"] for r in results]))
    avg_mcc = float(np.mean([r["mcc"]      for r in results]))

    if verbose:
        print(f"\n  {len(results)} folds  |  avg accuracy {avg_acc:.1%}  |  avg MCC {avg_mcc:.3f}")

    return results


# ── multi-timeframe probability helpers ───────────────────────────────────────

def compute_proba_series(
    candles:       np.ndarray,
    strategy_cls,
    model,
    scaler,
    feature_names: list,
    warmup:        int = 60,
) -> dict:
    """
    Run a trained sub-model (4H or 5M) over every bar of *candles* and return
    a probability dict keyed by bar timestamp.

    Parameters
    ----------
    candles       : ndarray (N, 6) in Jesse format — the sub-model's timeframe
    strategy_cls  : strategy class (TrendJudge4H or MomentumScout5M)
    model         : fitted sklearn estimator with predict_proba()
    scaler        : fitted StandardScaler
    feature_names : sorted list of feature names (from feature_names.pkl)
    warmup        : number of leading bars to skip (indicators need history)

    Returns
    -------
    dict  {timestamp_ms: {"prob_up": float, "prob_dn": float, "prob_neutral": float}}
    """
    strategy = strategy_cls()
    strategy.ml_mode = "deploy"
    strategy._model         = model
    strategy._scaler        = scaler
    strategy._feature_names = feature_names

    timestamps = []
    feature_rows = []
    for i in range(warmup, len(candles)):
        if i > 0 and i % 50_000 == 0:
            print(f"    ... {i:,} bars processed")
        strategy.candles = candles[: i + 1]
        strategy.index   = i - warmup

        features = strategy.ml_features()
        feature_rows.append([features[k] for k in feature_names])
        timestamps.append(int(candles[i, 0]))

    if not feature_rows:
        return {}

    feat_matrix = np.asarray(feature_rows, dtype=float)
    scaled      = scaler.transform(feat_matrix)
    scaled      = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
    proba_rows  = predict_proba_stable(model, scaled)
    classes     = [int(c) for c in model.classes_]

    result = {}
    for ts, proba in zip(timestamps, proba_rows):
        probs = {cls: float(p) for cls, p in zip(classes, proba)}
        result[ts] = {
            "prob_up":      probs.get( 1, 0.0),
            "prob_dn":      probs.get(-1, 0.0),
            "prob_neutral": probs.get( 0, 0.0),
        }

    return result


def align_probs_to_ref(
    probs_dict:  dict,
    ref_candles: np.ndarray,
    suffix:      str,
) -> dict:
    """
    Map sub-model probability outputs to the reference (15M) timeframe.

    For each bar in *ref_candles*, find the latest sub-model bar whose
    timestamp is ≤ the reference bar's timestamp (last-completed-bar rule).
    Uses bisect for O(log n) lookup.

    Parameters
    ----------
    probs_dict   : output of compute_proba_series() — {ts_ms: {prob_up, prob_dn, prob_neutral}}
    ref_candles  : ndarray (N, 6) — the 15M candle array
    suffix       : "_4h" or "_5m" — appended to key names in the output dict

    Returns
    -------
    dict  {ref_ts_ms: {"prob_up{suffix}": float,
                       "prob_dn{suffix}": float,
                       "prob_neutral{suffix}": float}}
    """
    sorted_ts = sorted(probs_dict.keys())
    result    = {}

    for bar in ref_candles:
        ref_ts = int(bar[0])

        # Find the rightmost sub-model timestamp that is ≤ ref_ts
        idx = bisect.bisect_right(sorted_ts, ref_ts) - 1
        if idx < 0:
            result[ref_ts] = {
                f"prob_up{suffix}":      1 / 3,
                f"prob_dn{suffix}":      1 / 3,
                f"prob_neutral{suffix}": 1 / 3,
            }
            continue

        p = probs_dict[sorted_ts[idx]]
        result[ref_ts] = {
            f"prob_up{suffix}":      p["prob_up"],
            f"prob_dn{suffix}":      p["prob_dn"],
            f"prob_neutral{suffix}": p["prob_neutral"],
        }

    return result
