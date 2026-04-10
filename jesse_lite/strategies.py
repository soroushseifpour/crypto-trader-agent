"""
Minimal Strategy base class — API-compatible with jesse.strategies.Strategy
for the subset used by TripleBarrierTest.
"""

import os
import pickle
import warnings
import numpy as np


def predict_proba_stable(model, X: np.ndarray) -> np.ndarray:
    """
    Run predict_proba() without re-entering joblib parallelism on every call.
    Forest inference for tiny batches is faster single-threaded here, and this
    also avoids the repeated sklearn/joblib warning seen in long tmux runs.
    """
    original_n_jobs = getattr(model, "n_jobs", None)
    changed_n_jobs = False

    if original_n_jobs not in (None, 1):
        try:
            model.n_jobs = 1
            changed_n_jobs = True
        except Exception:
            pass

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*sklearn\.utils\.parallel\.delayed.*",
                category=UserWarning,
                module=r"sklearn\.utils\.parallel",
            )
            return model.predict_proba(X)
    finally:
        if changed_n_jobs:
            model.n_jobs = original_n_jobs


class Strategy:
    """
    Base class for Jesse-lite strategies.

    Subclasses implement the same hooks as Jesse strategies:
      before()            — called on every bar before entry logic
      should_long()       — return True to go long this bar
      should_short()      — return True to go short this bar
      go_long()           — set self.buy, self.stop_loss, self.take_profit
      go_short()          — set self.sell, self.stop_loss, self.take_profit
      ml_features()       — return feature dict for ML model

    Framework-injected attributes (set by research.py before each bar):
      self.candles        — ndarray of all bars up to and including current
      self.index          — int, 0-based trading-bar index (excludes warmup)
    """

    ml_mode = "gather"

    def __init__(self):
        # Framework sets these before each bar call
        self.candles = None
        self.index   = 0

        # Gather-mode book-keeping
        self._pending_features = None
        self._data_points      = []

        # Deploy-mode: lazy-loaded model artefacts
        self._model         = None
        self._scaler        = None
        self._feature_names = None

        # Deploy-mode: per-bar proba cache (avoids double computation)
        self._proba_bar    = -1
        self._proba_result = None

        # Trade signals — set by go_long / go_short
        self._buy         = None
        self._sell        = None
        self._stop_loss   = None
        self._take_profit = None

    # ── price helper ──────────────────────────────────────────────────────────

    @property
    def price(self) -> float:
        """Last close price."""
        return float(self.candles[-1, 2])

    # ── gather-mode ML helpers ────────────────────────────────────────────────

    def record_features(self, features: dict) -> None:
        """Store features for the current bar (waiting for a label)."""
        self._pending_features = {"time": int(self.index), **features}

    def record_label(self, name: str, label: int) -> None:
        """Pair the stored features with *label* and emit a data point."""
        if self._pending_features is not None:
            dp = dict(self._pending_features)
            dp["label"] = label
            self._data_points.append(dp)
            self._pending_features = None

    # ── deploy-mode ML helpers ────────────────────────────────────────────────

    def ml_predict_proba(self) -> dict:
        """
        Return {class_label: probability} using the saved model artefacts.
        Result is cached for the current bar so should_long and should_short
        share one call to ml_features().
        """
        if self._proba_bar == self.index and self._proba_result is not None:
            return self._proba_result

        # Lazy-load model artefacts on first call
        if self._model is None:
            strategy_dir = os.path.join("strategies", self.__class__.__name__)
            try:
                with open(os.path.join(strategy_dir, "model.pkl"),         "rb") as f:
                    self._model = pickle.load(f)
                with open(os.path.join(strategy_dir, "scaler.pkl"),        "rb") as f:
                    self._scaler = pickle.load(f)
                with open(os.path.join(strategy_dir, "feature_names.pkl"), "rb") as f:
                    self._feature_names = pickle.load(f)
            except FileNotFoundError:
                result = {1: 0.0, 0: 1.0, -1: 0.0}
                self._proba_bar, self._proba_result = self.index, result
                return result

        features = self.ml_features()
        feat_vec = np.array([[features[k] for k in self._feature_names]])
        scaled   = self._scaler.transform(feat_vec)
        scaled   = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
        proba    = predict_proba_stable(self._model, scaled)[0]
        result   = {int(c): float(p) for c, p in zip(self._model.classes_, proba)}

        self._proba_bar    = self.index
        self._proba_result = result
        return result

    def ml_features(self) -> dict:
        """Override in subclass to return a feature dict."""
        return {}

    # ── trade signal properties ───────────────────────────────────────────────

    @property
    def buy(self):             return self._buy
    @buy.setter
    def buy(self, v):          self._buy = v

    @property
    def sell(self):            return self._sell
    @sell.setter
    def sell(self, v):         self._sell = v

    @property
    def stop_loss(self):       return self._stop_loss
    @stop_loss.setter
    def stop_loss(self, v):    self._stop_loss = v

    @property
    def take_profit(self):     return self._take_profit
    @take_profit.setter
    def take_profit(self, v):  self._take_profit = v

    # ── hooks (override in subclass) ──────────────────────────────────────────

    def before(self)       -> None: pass
    def should_long(self)  -> bool: return False
    def should_short(self) -> bool: return False
    def go_long(self)      -> None: pass
    def go_short(self)     -> None: pass
