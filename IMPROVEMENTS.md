# Triple-Barrier ML Strategy — Improvements for Real Stock Investing

The current project validates the pipeline on synthetic data. Below is a prioritized roadmap to adapt it for real stock investing.

---

## Priority 1 — Real Market Data

Replace synthetic candles with actual stock price data using `yfinance` (free, no API key needed).

```python
import yfinance as yf

df = yf.download("AAPL", period="2y", interval="1d")

# Convert to candle array format [timestamp, open, close, high, low, volume]
import numpy as np
candles = np.array([
    [int(ts.timestamp() * 1000), row.Open, row.Close, row.High, row.Low, row.Volume]
    for ts, row in df.iterrows()
])
```

**Install:** `pip install yfinance`

---

## Priority 2 — More Realistic Backtesting

The current backtest is overly optimistic. Three fixes:

### 2a. Add Fees and Slippage
```python
FEE_PCT    = 0.001   # 0.1% commission per trade
SLIPPAGE   = 0.0005  # 0.05% slippage on fill
```

### 2b. Walk-Forward Validation
Instead of a single 80/20 split, train on a rolling window and test on the next unseen period:

```
Window 1:  Train Jan–Dec 2022  →  Test Jan 2023
Window 2:  Train Feb 2022–Jan 2023  →  Test Feb 2023
Window 3:  Train Mar 2022–Feb 2023  →  Test Mar 2023
...
```

This prevents the model from learning patterns that don't hold in future data.

### 2c. Avoid Look-Ahead Bias
Never let the model see data beyond the current bar during training. The current chronological split already helps, but confirm that no feature uses future information.

---

## Priority 3 — Better Features for Stocks ✅ Complete

All 6 planned features have been implemented. The model now uses **17 features** (up from 10).

| Feature | Formula | Status |
|---|---|---|
| Volume ratio | (vol / avg_vol_20) − 1 | ✅ `volume_ratio` |
| PVT (5-bar) | Σ log_return × vol_deviation | ✅ `pvt_5` |
| VWAP distance | (price − VWAP_20) / price | ✅ `vwap_dist` |
| Relative strength vs SPY | stock log_return − SPY log_return | ✅ `spy_rs` |
| Days to earnings | min(days, 90) / 90 via yfinance | ✅ `earn_dist` |
| VIX level | (VIX − 20) / 20 via yfinance | ✅ `vix_norm` |
| 52-week high distance | (price − 252bar_high) / price | ✅ `high_52w_dist` |

**Implementation notes:**
- `vwap_dist` and `high_52w_dist` are computed directly from `self.candles` — no external data needed
- `vix_norm`, `spy_rs`, and `earn_dist` are injected per bar via `TripleBarrierTest._ext_data`, populated by `build_ext_data(candles, ticker)` in `triple_barrier.py`
- Crypto tickers (BTC-USD) have no earnings calendar — `earn_dist` defaults to `1.0` (neutral)
- Synthetic data: `vix_norm=0`, `spy_rs=0`, `earn_dist=1.0`, `pvt_5=0`, `volume_ratio=0` (all neutral)

---

## Priority 4 — Risk Management

The current strategy bets a fixed $1,000 per trade regardless of account size. For real investing:

### Position Sizing (Kelly / Fixed-Fraction)
```python
RISK_PER_TRADE = 0.01   # risk 1% of account per trade

def position_size(balance, entry, stop):
    risk_amount = balance * RISK_PER_TRADE
    distance    = abs(entry - stop)
    return risk_amount / distance  # qty
```

### Portfolio Rules
| Rule | Value | Reason |
|---|---|---|
| Max concurrent positions | 5 | Limits concentration risk |
| Max drawdown circuit breaker | −10% from peak | Stops trading in bad regimes |
| Max sector exposure | 30% | Prevents sector blowup |
| Correlation filter | skip if corr > 0.8 with open position | Avoids doubling up on same risk |

---

## Priority 5 — Multi-Stock Universe

Instead of trading one stock, scan a basket and only take the highest-confidence signals.

```python
UNIVERSE = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
            "META", "TSLA", "JPM", "V", "UNH"]

# Each bar: score all stocks, rank by ML confidence, enter top 3
signals = []
for ticker in UNIVERSE:
    probs = model.predict_proba(features[ticker])
    signals.append({"ticker": ticker, "prob_up": probs[1], "prob_dn": probs[-1]})

top_longs  = sorted(signals, key=lambda x: x["prob_up"],  reverse=True)[:3]
top_shorts = sorted(signals, key=lambda x: x["prob_dn"],  reverse=True)[:3]
```

---

## Priority 6 — Better ML Model

The Random Forest on clean synthetic data scores 99.7%. On noisy real market data, expect 55–65%. Improvements:

### Switch to LightGBM
```python
import lightgbm as lgb

estimator = lgb.LGBMClassifier(
    n_estimators   = 500,
    learning_rate  = 0.05,
    max_depth      = 6,
    class_weight   = "balanced",
    random_state   = 42,
)
```

**Install:** `pip install lightgbm`

### Calibrate Probabilities
The raw model probabilities may be over/under-confident. Calibration makes them meaningful:

```python
from sklearn.calibration import CalibratedClassifierCV

calibrated = CalibratedClassifierCV(estimator, method="isotonic", cv=3)
```

### Monitor Feature Importance
After training, log which features drive predictions. If one feature dominates, the model may be overfitting to it:

```python
import pandas as pd
importance = pd.Series(
    model.feature_importances_,
    index=feature_names
).sort_values(ascending=False)
print(importance)
```

---

## Priority 7 — Live Trading Connection

Once backtesting on real data looks good, connect to a broker for **paper trading** first.

### Alpaca (recommended — free paper trading API)
```python
import alpaca_trade_api as tradeapi

api = tradeapi.REST(API_KEY, SECRET_KEY, base_url="https://paper-api.alpaca.markets")

# Place a limit order
api.submit_order(
    symbol     = "AAPL",
    qty        = 10,
    side       = "buy",
    type       = "limit",
    limit_price = entry_price,
    time_in_force = "day",
)
```

**Install:** `pip install alpaca-trade-api`

---

## Suggested Implementation Order

```
Step 1  →  Plug in yfinance data, run existing pipeline on real stock (e.g., AAPL)
Step 2  →  Add fees/slippage to backtest, see how metrics change
Step 3  →  Implement walk-forward validation
Step 4  →  Add volume ratio + VWAP features
Step 5  →  Switch to LightGBM + calibrated probabilities
Step 6  →  Expand to multi-stock universe with position sizing
Step 7  →  Paper trade on Alpaca for 1–3 months
Step 8  →  Go live with small capital
```

---

## Expected Realistic Performance on Real Data

| Metric | Synthetic (current) | Real Market (realistic) |
|---|---|---|
| Accuracy | 99.7% | 55–65% |
| Win rate | 99.83% | 50–60% |
| Sharpe ratio | 22.84 | 0.8–1.5 |
| Annual return | +251% | 15–40% |

The synthetic results are intentionally perfect — they prove the pipeline works. Real markets are noisy and the bar is much lower. A Sharpe above 1.0 and consistent profitability after fees is a strong result in practice.

---

*Based on the `triple_barrier.py` pipeline — jesse_lite implementation*
