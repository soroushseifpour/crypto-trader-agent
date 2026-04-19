import numpy as np
import jesse_lite.indicators as ta
from jesse_lite.strategies import Strategy


class MetaTrader15M(Strategy):
    """
    15-Minute Meta Trader — Phase C model in the MTF stacked architecture.
    This is the ONLY model that opens real trades.

    Features: 17 candle-based (same as TripleBarrierTest) + 6 probability
    features injected from TrendJudge4H and MomentumScout5M = 23 total.

    The 6 probability features are pre-computed by the orchestrator for every
    15M bar and injected via _ext_data before gather / deploy:
      prob_up_4h      — TrendJudge4H says macro is bullish
      prob_dn_4h      — TrendJudge4H says macro is bearish
      prob_neutral_4h — TrendJudge4H sees sideways / no trend
      prob_up_5m      — MomentumScout5M sees bullish micro momentum
      prob_dn_5m      — MomentumScout5M sees bearish micro momentum
      prob_neutral_5m — MomentumScout5M sees neutral 5M

    _ext_data schema (same dict format as TripleBarrierTest):
      {timestamp_ms: {
          "vix":           float,   (optional — for vix_norm feature)
          "btc_rs":        float,   (optional — 0 for BTC itself)
          "prob_up_4h":    float,
          "prob_dn_4h":    float,
          "prob_neutral_4h": float,
          "prob_up_5m":    float,
          "prob_dn_5m":    float,
          "prob_neutral_5m": float,
      }}

    Entry logic (deploy mode):
      Long:   supertrend bullish AND prob(+1) >= ML_LONG_THRESHOLD
                                 AND prob(+1) > prob(-1) × 1.2
      Short:  supertrend bearish AND prob(-1) >= ML_SHORT_THRESHOLD
                                 AND prob(-1) > prob(+1) × 1.2

    Barrier calibration:
      SL_MULTIPLIER    = 1.5  (stop  = ATR × 1.5)
      TP_MULTIPLIER    = 3.0  (target = ATR × 3.0 → 2:1 R:R)
      vertical_barrier = 20   (~5 hours at 15M/bar)
    """

    ML_LONG_THRESHOLD  = 0.60   # only trade when prob(long)  > 60% — reduces fee drag
    ML_SHORT_THRESHOLD = 0.60   # only trade when prob(short) > 60%
    vertical_barrier   = 20       # ~5 hours at 15M/bar
    MIN_DISTANCE_PCT   = 0.01
    SL_MULTIPLIER      = 1.5      # stop-loss  = ATR × 1.5  (tighter)
    TP_MULTIPLIER      = 3.0      # take-profit = ATR × 3.0  (wider → 2:1 R:R)

    # gather-mode state
    _features_recorded = False
    _record_index      = 0
    _barrier_upper     = None
    _barrier_lower     = None

    # Populated by orchestrator before each phase:
    #   {ts_ms: {prob_up_4h, prob_dn_4h, prob_neutral_4h,
    #            prob_up_5m, prob_dn_5m, prob_neutral_5m,
    #            vix (optional), btc_rs (optional)}}
    _ext_data: dict = {}

    @property
    def _sl_distance(self) -> float:
        """Stop-loss distance: ATR × 1.5, floored at 1% of price."""
        return max(ta.atr(self.candles) * self.SL_MULTIPLIER,
                   self.price * self.MIN_DISTANCE_PCT)

    @property
    def _tp_distance(self) -> float:
        """Take-profit distance: ATR × 3.0 (2:1 R:R vs stop-loss)."""
        return max(ta.atr(self.candles) * self.TP_MULTIPLIER,
                   self.price * self.MIN_DISTANCE_PCT * 2)

    def ml_features(self) -> dict:
        """
        23 features: 17 candle-based + 6 probability features from sub-models.
        The 6 prob features default to neutral (0.33 each) when not present
        in _ext_data, so gather mode works even before sub-model training.
        """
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

        # ── 6 probability features from sub-models ────────────────────────────
        # Default: equal probability across classes (0.333…) when not injected
        prob_up_4h      = float(ext.get("prob_up_4h",      1 / 3))
        prob_dn_4h      = float(ext.get("prob_dn_4h",      1 / 3))
        prob_neutral_4h = float(ext.get("prob_neutral_4h", 1 / 3))
        prob_up_5m      = float(ext.get("prob_up_5m",      1 / 3))
        prob_dn_5m      = float(ext.get("prob_dn_5m",      1 / 3))
        prob_neutral_5m = float(ext.get("prob_neutral_5m", 1 / 3))

        return {
            # ── 14 candle features ─────────────────────────────────────────────
            "adx_centered":    (float(ta.adx(self.candles)) - 25) / 25,
            "atr_pct":         atr / price,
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
            "volume_ratio":    volume_ratio,
            "vwap_dist":       vwap_dist,
            # ── 6 probability features from sub-models ─────────────────────────
            "prob_dn_4h":      prob_dn_4h,
            "prob_dn_5m":      prob_dn_5m,
            "prob_neutral_4h": prob_neutral_4h,
            "prob_neutral_5m": prob_neutral_5m,
            "prob_up_4h":      prob_up_4h,
            "prob_up_5m":      prob_up_5m,
        }

    def should_long(self) -> bool:
        if self.ml_mode == "gather":
            return False
        probs   = self.ml_predict_proba()
        prob_up = probs.get(1, 0.0)
        prob_dn = probs.get(-1, 0.0)
        return prob_up >= self.ML_LONG_THRESHOLD and prob_up > prob_dn * 1.2

    def should_short(self) -> bool:
        if self.ml_mode == "gather":
            return False
        probs   = self.ml_predict_proba()
        prob_dn = probs.get(-1, 0.0)
        prob_up = probs.get(1, 0.0)
        return prob_dn >= self.ML_SHORT_THRESHOLD and prob_dn > prob_up * 1.2

    def go_long(self) -> None:
        entry = self.price
        self.buy         = 1.0, entry
        self.stop_loss   = 1.0, entry - self._sl_distance
        self.take_profit = 1.0, entry + self._tp_distance

    def go_short(self) -> None:
        entry = self.price
        self.sell        = 1.0, entry
        self.stop_loss   = 1.0, entry + self._sl_distance
        self.take_profit = 1.0, entry - self._tp_distance

    def before(self) -> None:
        if self.ml_mode != "gather":
            return

        if not self._features_recorded:
            self.record_features(self.ml_features())
            self._barrier_upper     = self.price + self._tp_distance
            self._barrier_lower     = self.price - self._sl_distance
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
