"""
Jesse-compatible technical indicators — pure NumPy/pandas implementation.

Candle column layout (Jesse format):
  [0] timestamp   [1] open   [2] close   [3] high   [4] low   [5] volume

All functions accept the same candles ndarray that jesse.indicators accept
and return the *last* (most recent) value, just like Jesse does.

Performance note: each function operates on at most _WINDOW=400 bars so
the inner loops run in O(1) amortised time relative to total candle history.
"""

from dataclasses import dataclass
import numpy as np

# ── column helpers ────────────────────────────────────────────────────────────
_W = 400          # sliding-window size
_C, _H, _L = 2, 3, 4   # close / high / low column indices


def _tail(candles):
    """Return the last _W rows (or all rows if fewer)."""
    return candles[-_W:] if len(candles) > _W else candles


def _tr(highs, lows, closes):
    """True-range array for a candle slice (numpy, no Python loop)."""
    n = len(highs)
    prev_c = np.empty(n)
    prev_c[0] = closes[0]
    prev_c[1:] = closes[:-1]
    return np.maximum(
        highs - lows,
        np.maximum(np.abs(highs - prev_c), np.abs(lows - prev_c)),
    )


# ── return types ──────────────────────────────────────────────────────────────

@dataclass
class KeltnerResult:
    upperband:  float
    lowerband:  float
    middleband: float


@dataclass
class SupertrendResult:
    trend:     float
    direction: int   # +1 = bullish, -1 = bearish


# ── indicators ────────────────────────────────────────────────────────────────

def ema(candles, period: int) -> float:
    """Exponential moving average of close (standard, α = 2/(period+1))."""
    data   = _tail(candles)
    closes = data[:, _C].astype(float)
    alpha  = 2.0 / (period + 1)
    val    = closes[0]
    for c in closes[1:]:
        val = alpha * c + (1.0 - alpha) * val
    return float(val)


def atr(candles, period: int = 14) -> float:
    """Average True Range — Wilder smoothing (α = 1/period)."""
    data   = _tail(candles)
    highs  = data[:, _H].astype(float)
    lows   = data[:, _L].astype(float)
    closes = data[:, _C].astype(float)
    tr_arr = _tr(highs, lows, closes)
    n      = len(tr_arr)
    if n <= period:
        return float(np.mean(tr_arr))
    val   = float(np.mean(tr_arr[:period]))
    alpha = 1.0 / period
    for v in tr_arr[period:]:
        val = val * (1.0 - alpha) + v * alpha
    return float(val)


def rsi(candles, period: int = 14) -> float:
    """Relative Strength Index — Wilder smoothing."""
    data   = _tail(candles)
    closes = data[:, _C].astype(float)
    if len(closes) < period + 1:
        return 50.0
    delta = np.diff(closes)
    gains  = np.where(delta > 0,  delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)
    avg_g  = float(np.mean(gains[:period]))
    avg_l  = float(np.mean(losses[:period]))
    for g, l in zip(gains[period:], losses[period:]):
        avg_g = (avg_g * (period - 1) + g) / period
        avg_l = (avg_l * (period - 1) + l) / period
    if avg_l == 0.0:
        return 100.0
    return float(100.0 - 100.0 / (1.0 + avg_g / avg_l))


def adx(candles, period: int = 14) -> float:
    """Average Directional Index — Wilder smoothing."""
    data   = _tail(candles)
    n      = len(data)
    if n < period + 2:
        return 25.0
    highs  = data[:, _H].astype(float)
    lows   = data[:, _L].astype(float)
    closes = data[:, _C].astype(float)

    tr_arr   = _tr(highs, lows, closes)
    plus_dm  = np.zeros(n)
    minus_dm = np.zeros(n)
    for i in range(1, n):
        up   = highs[i] - highs[i - 1]
        down = lows[i - 1] - lows[i]
        plus_dm[i]  = up   if (up > down   and up > 0)   else 0.0
        minus_dm[i] = down if (down > up   and down > 0) else 0.0

    # Wilder initial sums (bars 1..period)
    sm_tr  = float(np.sum(tr_arr[1: period + 1]))
    sm_pls = float(np.sum(plus_dm[1: period + 1]))
    sm_mns = float(np.sum(minus_dm[1: period + 1]))

    dx_list = []
    for i in range(period + 1, n):
        sm_tr  = sm_tr  - sm_tr  / period + tr_arr[i]
        sm_pls = sm_pls - sm_pls / period + plus_dm[i]
        sm_mns = sm_mns - sm_mns / period + minus_dm[i]
        if sm_tr > 0:
            pdi    = 100.0 * sm_pls / sm_tr
            mdi    = 100.0 * sm_mns / sm_tr
            di_sum = pdi + mdi
            dx_list.append(100.0 * abs(pdi - mdi) / di_sum if di_sum > 0 else 0.0)

    if not dx_list:
        return 25.0
    if len(dx_list) < period:
        return float(np.mean(dx_list))

    adx_val = float(np.mean(dx_list[:period]))
    for dx in dx_list[period:]:
        adx_val = adx_val * (1.0 - 1.0 / period) + dx * (1.0 / period)
    return adx_val


def keltner(candles, period: int = 20, multiplier: float = 2.0) -> KeltnerResult:
    """Keltner channel: EMA(period) ± multiplier × ATR(period)."""
    mid = ema(candles, period)
    a   = atr(candles, period)
    return KeltnerResult(
        upperband  = mid + multiplier * a,
        lowerband  = mid - multiplier * a,
        middleband = mid,
    )


def supertrend(candles, period: int = 10, multiplier: float = 3.0) -> SupertrendResult:
    """Supertrend indicator (last bar)."""
    data   = _tail(candles)
    n      = len(data)
    if n < 2:
        return SupertrendResult(trend=float(data[-1, _C]), direction=1)

    highs  = data[:, _H].astype(float)
    lows   = data[:, _L].astype(float)
    closes = data[:, _C].astype(float)

    # Per-bar ATR (Wilder)
    tr_arr  = _tr(highs, lows, closes)
    atr_arr = np.empty(n)
    atr_arr[0] = tr_arr[0]
    alpha   = 1.0 / period
    for i in range(1, n):
        atr_arr[i] = atr_arr[i - 1] * (1.0 - alpha) + tr_arr[i] * alpha

    hl2    = (highs + lows) / 2.0
    ub_raw = hl2 + multiplier * atr_arr
    lb_raw = hl2 - multiplier * atr_arr

    # Carry-forward band adjustment
    final_ub = ub_raw.copy()
    final_lb = lb_raw.copy()
    for i in range(1, n):
        final_ub[i] = (ub_raw[i]
                       if ub_raw[i] < final_ub[i - 1] or closes[i - 1] > final_ub[i - 1]
                       else final_ub[i - 1])
        final_lb[i] = (lb_raw[i]
                       if lb_raw[i] > final_lb[i - 1] or closes[i - 1] < final_lb[i - 1]
                       else final_lb[i - 1])

    trend_arr = np.empty(n)
    dir_arr   = np.ones(n, dtype=int)
    trend_arr[0] = final_lb[0]

    for i in range(1, n):
        if dir_arr[i - 1] == 1:
            if closes[i] < final_lb[i]:
                dir_arr[i]   = -1
                trend_arr[i] = final_ub[i]
            else:
                dir_arr[i]   = 1
                trend_arr[i] = final_lb[i]
        else:
            if closes[i] > final_ub[i]:
                dir_arr[i]   = 1
                trend_arr[i] = final_lb[i]
            else:
                dir_arr[i]   = -1
                trend_arr[i] = final_ub[i]

    return SupertrendResult(trend=float(trend_arr[-1]), direction=int(dir_arr[-1]))
