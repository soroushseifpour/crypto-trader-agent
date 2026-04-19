import numpy as np
import jesse_lite.indicators as ta
from jesse_lite.strategies import Strategy


class MomentumScout5M(Strategy):
    """
    5-Minute Momentum Scout — Phase B model in the MTF stacked architecture.

    Trained on 5M candles. Predicts micro momentum:
      +1  bullish momentum building  (price likely to accelerate up)
       0  neutral / consolidating
      -1  bearish momentum / fading

    Output probabilities (prob_up_5m, prob_dn_5m, prob_neutral_5m) are
    consumed as features by MetaTrader15M. This model does NOT open trades.

    Features (12 — focused on micro momentum, volume, and bar-level pressure):
      rsi_centered  (RSI − 50) / 50
      log_return_1  log(close[-1] / close[-2])          — single-bar momentum
      log_return_3  log(close[-1] / close[-4])          — 15-min momentum view
      volume_ratio  (vol / avg_vol_20) − 1              — volume burst detection
      pvt_3         3-bar price-volume trend
      ema9_dist     (price − EMA9) / EMA9               — stretch vs fast EMA
      atr_pct       ATR / price                         — micro volatility regime
      keltner_pos   (price − lower) / channel_width     — breakout detection
      vwap_dist     (price − VWAP_20) / price           — distance from 5M VWAP
      body_pct      (close − low) / (high − low)        — bar buy/sell pressure proxy
      price_accel   log_return_1 − log_return_1_prev    — momentum acceleration
      vol_accel     (vol[-1] / vol[-2]) − 1             — volume acceleration

    Barrier calibration:
      ATR_MULTIPLIER   = 1.5   (tighter on 5M — momentum windows are short)
      vertical_barrier = 12   (~1 hour at 5M/bar)
    """

    vertical_barrier = 12      # ~1 hour at 5M/bar
    MIN_DISTANCE_PCT  = 0.005  # 0.5% floor — price moves fast on 5M
    ATR_MULTIPLIER    = 1.5

    # gather-mode state
    _features_recorded = False
    _record_index      = 0
    _barrier_upper     = None
    _barrier_lower     = None

    # No external data needed — pure candle-based features
    _ext_data: dict = {}

    @property
    def _distance(self) -> float:
        atr_dist    = ta.atr(self.candles) * self.ATR_MULTIPLIER
        price_floor = self.price * self.MIN_DISTANCE_PCT
        return max(atr_dist, price_floor)

    def ml_features(self) -> dict:
        price    = self.price
        closes   = self.candles[:, 2].astype(float)
        vol_arr  = self.candles[:, 5].astype(float)
        high_arr = self.candles[:, 3].astype(float)
        low_arr  = self.candles[:, 4].astype(float)

        log_ret1 = float(np.log(closes[-1] / closes[-2])) if closes[-2] != 0 else 0.0
        log_ret3 = float(np.log(closes[-1] / closes[-4])) if len(closes) >= 4 and closes[-4] != 0 else 0.0

        # Price acceleration: change in 1-bar return vs previous bar
        # Positive = momentum building; negative = momentum fading
        log_ret1_prev = float(np.log(closes[-2] / closes[-3])) if len(closes) >= 3 and closes[-3] != 0 else 0.0
        price_accel   = log_ret1 - log_ret1_prev

        # Bar close position [0..1]: proxy for buy/sell pressure within the bar
        # 1.0 = closed at high (strong buying); 0.0 = closed at low (strong selling)
        bar_range  = float(high_arr[-1] - low_arr[-1])
        body_pct   = float((closes[-1] - low_arr[-1]) / bar_range) if bar_range > 1e-9 else 0.5

        # Volume acceleration: this bar's volume vs previous bar's volume
        vol_accel  = float(vol_arr[-1] / vol_arr[-2] - 1.0) if len(vol_arr) >= 2 and vol_arr[-2] > 0 else 0.0

        avg_vol      = float(np.mean(vol_arr[-20:])) if len(vol_arr) >= 20 else float(np.mean(vol_arr))
        avg_vol      = avg_vol if avg_vol > 0 else 1.0
        volume_ratio = float(vol_arr[-1]) / avg_vol - 1.0

        # 3-bar price-volume trend
        n_pvt = min(len(closes), 4)
        pvt_3 = 0.0
        if n_pvt >= 2:
            c_pvt = closes[-n_pvt:]
            v_pvt = vol_arr[-n_pvt:]
            for i in range(1, len(c_pvt)):
                if c_pvt[i - 1] != 0:
                    pvt_3 += float(np.log(c_pvt[i] / c_pvt[i - 1])) * (v_pvt[i] / avg_vol - 1.0)

        ema9     = ta.ema(self.candles, 9) + 1e-9
        atr      = ta.atr(self.candles) + 1e-9
        keltner  = ta.keltner(self.candles)
        kelt_w   = (keltner.upperband - keltner.lowerband) + 1e-9

        n_vwap   = min(20, len(closes))
        tp       = (high_arr[-n_vwap:] + low_arr[-n_vwap:] + closes[-n_vwap:]) / 3
        vol_w    = vol_arr[-n_vwap:]
        vol_sum  = float(np.sum(vol_w))
        vwap     = float(np.sum(tp * vol_w)) / vol_sum if vol_sum > 0 else price
        vwap_dist = (price - vwap) / price if price != 0 else 0.0

        return {
            "atr_pct":      atr / price,
            "body_pct":     body_pct,
            "ema9_dist":    (price - ema9) / ema9,
            "keltner_pos":  (price - keltner.lowerband) / kelt_w,
            "log_return_1": log_ret1,
            "log_return_3": log_ret3,
            "price_accel":  price_accel,
            "pvt_3":        pvt_3,
            "rsi_centered": (float(ta.rsi(self.candles)) - 50) / 50,
            "vol_accel":    vol_accel,
            "volume_ratio": volume_ratio,
            "vwap_dist":    vwap_dist,
        }

    def should_long(self)  -> bool: return False   # this model never trades
    def should_short(self) -> bool: return False

    def before(self) -> None:
        if self.ml_mode != "gather":
            return

        if not self._features_recorded:
            self.record_features(self.ml_features())
            self._barrier_upper     = self.price + self._distance
            self._barrier_lower     = self.price - self._distance
            self._record_index      = self.index
            self._features_recorded = True
            return

        upper_touched    = self.price >= self._barrier_upper
        lower_touched    = self.price <= self._barrier_lower
        vertical_touched = (self.index - self._record_index) >= self.vertical_barrier

        if upper_touched or lower_touched or vertical_touched:
            label = 1 if upper_touched else (-1 if lower_touched else 0)
            self.record_label("triple_barrier", label)
            self._features_recorded = False
            self._barrier_upper     = None
            self._barrier_lower     = None
