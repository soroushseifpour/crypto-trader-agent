import numpy as np
import jesse_lite.indicators as ta
from jesse_lite.strategies import Strategy




class TripleBarrierTest(Strategy):
    """
    Crypto triple-barrier strategy with full gather + deploy support.

    GATHER MODE  (ml_mode = "gather")
    ─────────────────────────────────
    Runs the triple-barrier labeling loop entirely inside before().
    No real trades are opened. One observation window is open at a time;
    it closes when the first of three barriers is hit:

      Upper barrier    (price + _distance)       →  label  +1  (profit target)
      Lower barrier    (price - _distance)       →  label  -1  (stop-loss)
      Vertical barrier (vertical_barrier bars)   →  label   0  (time expiry)

    The barrier distance is ATR * ATR_MULTIPLIER, which scales naturally
    with the current volatility regime — wide in volatile markets, tight
    in quiet ones.

    DEPLOY MODE  (ml_mode = "deploy")
    ──────────────────────────────────
    Uses the trained multiclass Random Forest to score each bar.
    The model predicts the probability of each outcome class (+1, 0, -1).

    Entry: supertrend direction is the primary signal (no hard ADX gate —
    the ML model is responsible for filtering quality).  An entry is taken
    only when the model is sufficiently confident:
      Long:   supertrend bullish  AND  prob(+1) >= ML_LONG_THRESHOLD
                                  AND  prob(+1) > prob(-1) * 1.2
      Short:  supertrend bearish  AND  prob(-1) >= ML_SHORT_THRESHOLD
                                  AND  prob(-1) > prob(+1) * 1.2

    Exit: triple-barrier symmetric stops mirror the labeling barriers so
    that what the model learned during gather is what it trades in deploy:
      • stop_loss   = entry ∓ _distance   (lower/upper barrier)
      • take_profit = entry ± _distance   (upper/lower barrier)

    Note: actual entry price, position sizing, fees, and slippage are all
    handled by the backtest engine in jesse_lite/research.py. The strategy
    only signals direction and provides the barrier distance.

    Features (17 total, used in alphabetical order by train_model):
      adx_centered    — (ADX - 25) / 25
      atr_pct         — ATR / price
      btc_rs          — asset log_return - BTC log_return (0 for BTC itself)
      earn_dist       — always 1.0 for crypto (no earnings calendar)
      ema21_50_ratio  — (EMA21 - EMA50) / EMA50
      ema9_21_ratio   — (EMA9 - EMA21) / EMA21
      ema9_dist       — (price - EMA9) / EMA9
      high_52w_dist   — (price - 252bar_high) / price
      keltner_pos     — position within the Keltner channel [0..1]
      log_return_1    — log(close[-1] / close[-2])
      log_return_5    — log(close[-1] / close[-6])
      pvt_5           — 5-bar price-volume trend
      rsi_centered    — (RSI - 50) / 50
      supertrend_dist — (price - supertrend) / ATR
      vix_norm        — (VIX - 20) / 20
      volume_ratio    — (vol / avg_vol_20) - 1
      vwap_dist       — (price - VWAP_20) / price

    Barrier distance:
      _distance = max(ATR * 2,  price * MIN_DISTANCE_PCT)
      The floor (1% of price) prevents near-zero ATR from collapsing both
      barriers onto the entry price, which would make every window fire on
      bar 1 regardless of regime.
    """

    ML_LONG_THRESHOLD  = 0.45       # minimum prob(+1) to enter long
    ML_SHORT_THRESHOLD = 0.45       # minimum prob(-1) to enter short
    vertical_barrier   = 50         # max bars before vertical barrier fires
    MIN_DISTANCE_PCT   = 0.01       # floor: at least 1% of price
    ATR_MULTIPLIER     = 2.0        # barrier distance = ATR * ATR_MULTIPLIER

    # ── gather-mode state ────────────────────────────────────────────────────
    _features_recorded = False
    _record_index      = 0
    _barrier_upper     = None
    _barrier_lower     = None

    # ── external cross-asset data ─────────────────────────────────────────────
    # Populated before gather/deploy with real data:
    #   TripleBarrierTest._ext_data[timestamp_ms] = {
    #       "vix": 18.5, "btc_rs": 0.003, "days_to_earn": 1.0
    #   }
    # When empty (synthetic / not provided) all features default to neutral.
    _ext_data: dict = {}

    # ── barrier distance ─────────────────────────────────────────────────────

    @property
    def _distance(self) -> float:
        atr_distance = ta.atr(self.candles) * self.ATR_MULTIPLIER
        price_floor  = self.price * self.MIN_DISTANCE_PCT
        return max(atr_distance, price_floor)

    # ── single source of truth for features ──────────────────────────────────

    def ml_features(self) -> dict:
        """
        Single source of truth for feature computation — called identically
        from gather mode and deploy mode. Every feature is normalised to be
        dimensionless so the model generalises across price regimes.

        Features
        --------
        adx_centered    : (ADX - 25) / 25
        atr_pct         : ATR / price
        btc_rs          : asset log_return - BTC log_return (altcoin strength vs BTC).
                          0 for BTC-USD itself. Requires _ext_data; defaults to 0.
        earn_dist       : always 1.0 for crypto (no earnings calendar).
        ema21_50_ratio  : (EMA21 - EMA50) / EMA50
        ema9_21_ratio   : (EMA9 - EMA21) / EMA21
        ema9_dist       : (price - EMA9) / EMA9
        high_52w_dist   : (price - 252bar_high) / price  — 0 at 52w high, <0 below
        keltner_pos     : (price - lower_band) / channel_width
        log_return_1    : log(close[-1] / close[-2])
        log_return_5    : log(close[-1] / close[-6])
        pvt_5           : Σ log_return × vol_deviation over 5 bars
        rsi_centered    : (RSI - 50) / 50
        supertrend_dist : (price - supertrend.trend) / ATR
        vix_norm        : (VIX - 20) / 20. Requires _ext_data; defaults to 0.
        volume_ratio    : (vol / avg_vol_20) - 1  — 0 = at average
        vwap_dist       : (price - VWAP_20) / price
        """
        atr   = ta.atr(self.candles) + 1e-9
        price = self.price

        ema9  = ta.ema(self.candles, 9)  + 1e-9
        ema21 = ta.ema(self.candles, 21) + 1e-9
        ema50 = ta.ema(self.candles, 50) + 1e-9

        closes    = self.candles[:, 2].astype(float)
        log_ret_1 = float(np.log(closes[-1] / closes[-2])) if closes[-2] != 0 else 0.0
        log_ret_5 = float(np.log(closes[-1] / closes[-6])) if len(closes) >= 6 and closes[-6] != 0 else 0.0

        keltner   = ta.keltner(self.candles)
        keltner_w = (keltner.upperband - keltner.lowerband) + 1e-9

        # ── volume features ───────────────────────────────────────────────────
        vol_arr  = self.candles[:, 5].astype(float)
        avg_vol  = float(np.mean(vol_arr[-20:])) if len(vol_arr) >= 20 else float(np.mean(vol_arr))
        avg_vol  = avg_vol if avg_vol > 0 else 1.0
        volume_ratio = float(vol_arr[-1]) / avg_vol - 1.0

        # 5-bar price-volume trend
        n_pvt = min(len(closes), 6)
        pvt_5 = 0.0
        if n_pvt >= 2:
            c_pvt = closes[-n_pvt:]
            v_pvt = vol_arr[-n_pvt:]
            for i in range(1, len(c_pvt)):
                if c_pvt[i - 1] != 0:
                    pvt_5 += float(np.log(c_pvt[i] / c_pvt[i - 1])) * (v_pvt[i] / avg_vol - 1.0)

        # ── cross-asset features (injected via _ext_data) ─────────────────────
        ts  = int(self.candles[-1, 0])
        ext = self.__class__._ext_data.get(ts, {})
        vix_norm  = (float(ext.get("vix",    20.0)) - 20.0) / 20.0
        btc_rs    =  float(ext.get("btc_rs",  0.0))
        earn_dist =  float(ext.get("days_to_earn", 1.0))

        # ── VWAP distance (20-bar rolling) ────────────────────────────────────
        high_arr = self.candles[:, 3].astype(float)
        low_arr  = self.candles[:, 4].astype(float)
        n_vwap   = min(20, len(closes))
        tp       = (high_arr[-n_vwap:] + low_arr[-n_vwap:] + closes[-n_vwap:]) / 3
        vol_w    = vol_arr[-n_vwap:]
        vol_sum  = float(np.sum(vol_w))
        vwap     = float(np.sum(tp * vol_w)) / vol_sum if vol_sum > 0 else price
        vwap_dist = (price - vwap) / price if price != 0 else 0.0

        # ── 52-week high distance (252-bar rolling max high) ──────────────────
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
            "keltner_pos":     (price - keltner.lowerband) / keltner_w,
            "log_return_1":    log_ret_1,
            "log_return_5":    log_ret_5,
            "pvt_5":           pvt_5,
            "rsi_centered":    (float(ta.rsi(self.candles)) - 50) / 50,
            "supertrend_dist": (price - ta.supertrend(self.candles).trend) / atr,
            "vix_norm":        vix_norm,
            "volume_ratio":    volume_ratio,
            "vwap_dist":       vwap_dist,
        }

    # ── entry / exit ─────────────────────────────────────────────────────────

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
        # qty = 1.0 placeholder — backtest engine overrides with risk-based sizing
        entry = self.price
        dist  = self._distance
        self.buy         = 1.0, entry
        self.stop_loss   = 1.0, entry - dist
        self.take_profit = 1.0, entry + dist

    def go_short(self) -> None:
        entry = self.price
        dist  = self._distance
        self.sell        = 1.0, entry
        self.stop_loss   = 1.0, entry + dist
        self.take_profit = 1.0, entry - dist

    # ── gather-mode triple-barrier loop ──────────────────────────────────────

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
