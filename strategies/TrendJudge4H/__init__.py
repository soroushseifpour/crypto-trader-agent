import numpy as np
import jesse_lite.indicators as ta
from jesse_lite.strategies import Strategy


class TrendJudge4H(Strategy):
    """
    4-Hour Trend Judge — Phase A model in the MTF stacked architecture.

    Trained on 4H candles. Predicts macro regime:
      +1  bullish trend (price likely to go higher over the next ~24 hours)
       0  sideways / no trend
      -1  bearish trend

    Output probabilities (prob_up_4h, prob_dn_4h, prob_neutral_4h) are
    consumed as features by MetaTrader15M. This model does NOT open trades.

    Features (17 — same set as the 15M daily model):
      adx_centered    (ADX − 25) / 25
      atr_pct         ATR / price
      btc_rs          0 for BTC (self-benchmark); altcoin log_return − BTC
      earn_dist       always 1.0 for crypto (no earnings calendar)
      ema21_50_ratio  (EMA21 − EMA50) / EMA50
      ema9_21_ratio   (EMA9 − EMA21) / EMA21
      ema9_dist       (price − EMA9) / EMA9
      high_52w_dist   (price − 252bar_high) / price
      keltner_pos     (price − lower) / channel_width
      log_return_1    log(close[-1] / close[-2])
      log_return_5    log(close[-1] / close[-6])
      pvt_5           5-bar price-volume trend
      rsi_centered    (RSI − 50) / 50
      supertrend_dist (price − supertrend) / ATR
      vix_norm        (VIX − 20) / 20
      volume_ratio    (vol / avg_vol_20) − 1
      vwap_dist       (price − VWAP_20) / price

    Barrier calibration:
      ATR_MULTIPLIER  = 2.0   (barrier = ATR × 2)
      vertical_barrier = 6   (~24 hours on 4H bars)
    """

    vertical_barrier = 6       # ~24 hours at 4H/bar
    MIN_DISTANCE_PCT  = 0.01
    ATR_MULTIPLIER    = 2.0

    # gather-mode state
    _features_recorded = False
    _record_index      = 0
    _barrier_upper     = None
    _barrier_lower     = None

    # external data injection: {timestamp_ms: {"vix": float, "btc_rs": float}}
    _ext_data: dict = {}

    @property
    def _distance(self) -> float:
        atr_dist    = ta.atr(self.candles) * self.ATR_MULTIPLIER
        price_floor = self.price * self.MIN_DISTANCE_PCT
        return max(atr_dist, price_floor)

    def ml_features(self) -> dict:
        atr   = ta.atr(self.candles) + 1e-9
        price = self.price

        ema9  = ta.ema(self.candles,  9) + 1e-9
        ema21 = ta.ema(self.candles, 21) + 1e-9
        ema50 = ta.ema(self.candles, 50) + 1e-9

        closes   = self.candles[:, 2].astype(float)
        log_ret1 = float(np.log(closes[-1] / closes[-2])) if closes[-2] != 0 else 0.0
        log_ret5 = float(np.log(closes[-1] / closes[-6])) if len(closes) >= 6 and closes[-6] != 0 else 0.0

        keltner  = ta.keltner(self.candles)
        kelt_w   = (keltner.upperband - keltner.lowerband) + 1e-9

        vol_arr  = self.candles[:, 5].astype(float)
        avg_vol  = float(np.mean(vol_arr[-20:])) if len(vol_arr) >= 20 else float(np.mean(vol_arr))
        avg_vol  = avg_vol if avg_vol > 0 else 1.0
        volume_ratio = float(vol_arr[-1]) / avg_vol - 1.0

        n_pvt = min(len(closes), 6)
        pvt_5 = 0.0
        if n_pvt >= 2:
            c_pvt = closes[-n_pvt:]
            v_pvt = vol_arr[-n_pvt:]
            for i in range(1, len(c_pvt)):
                if c_pvt[i - 1] != 0:
                    pvt_5 += float(np.log(c_pvt[i] / c_pvt[i - 1])) * (v_pvt[i] / avg_vol - 1.0)

        ts  = int(self.candles[-1, 0])
        ext = self.__class__._ext_data.get(ts, {})
        vix_norm  = (float(ext.get("vix",    20.0)) - 20.0) / 20.0
        btc_rs    =  float(ext.get("btc_rs",  0.0))
        earn_dist =  float(ext.get("days_to_earn", 1.0))

        high_arr  = self.candles[:, 3].astype(float)
        low_arr   = self.candles[:, 4].astype(float)
        n_vwap    = min(20, len(closes))
        tp        = (high_arr[-n_vwap:] + low_arr[-n_vwap:] + closes[-n_vwap:]) / 3
        vol_w     = vol_arr[-n_vwap:]
        vol_sum   = float(np.sum(vol_w))
        vwap      = float(np.sum(tp * vol_w)) / vol_sum if vol_sum > 0 else price
        vwap_dist = (price - vwap) / price if price != 0 else 0.0

        lookback      = min(252, len(self.candles))
        high_52w      = float(np.max(self.candles[-lookback:, 3]))
        high_52w_dist = (price - high_52w) / price if price > 0 else 0.0

        return {
            "adx_centered":    (float(ta.adx(self.candles)) - 25) / 25,
            "atr_pct":         atr / price,
            "btc_rs":          btc_rs,
            "earn_dist":       earn_dist,
            "ema21_50_ratio":  (ema21 - ema50) / ema50,
            "ema9_21_ratio":   (ema9  - ema21) / ema21,
            "ema9_dist":       (price - ema9)  / ema9,
            "high_52w_dist":   high_52w_dist,
            "keltner_pos":     (price - keltner.lowerband) / kelt_w,
            "log_return_1":    log_ret1,
            "log_return_5":    log_ret5,
            "pvt_5":           pvt_5,
            "rsi_centered":    (float(ta.rsi(self.candles)) - 50) / 50,
            "supertrend_dist": (price - ta.supertrend(self.candles).trend) / atr,
            "vix_norm":        vix_norm,
            "volume_ratio":    volume_ratio,
            "vwap_dist":       vwap_dist,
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
