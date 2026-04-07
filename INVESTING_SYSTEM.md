# Triple-Barrier — Real Stock Investing System

## What You Have Now

Two independent pieces that aren't yet connected:

| Component | What it does | Status |
|---|---|---|
| **Triple-barrier ML pipeline** (`triple_barrier.py` + `jesse_lite/` + strategy) | Gathers labeled data, trains a model, backtests trades using 10 technical features | Proven on synthetic data only |
| **Stock metrics scraper** (`metrics/stock_metrics.py`) | Pulls ~60 fundamental metrics per ticker (P/E, EPS, EBITDA, FCF, debt, growth rates, etc.) | Works on real stocks (NVDA, AAPL) |

**The gap:** These two systems don't talk to each other. The ML pipeline trades on pure technicals (RSI, EMA, ATR, supertrend), while the metrics scraper collects fundamentals the model never sees.

---

## The 3 Layers of a Complete System

### Layer 1 — Stock Selection (WHAT to trade)

This is where `stock_metrics.py` fits. Use the 60 fundamentals to filter and rank which stocks deserve capital. Not every stock is worth running the ML model on.

**Key metrics already collected that matter most:**
- **Revenue growth + EPS growth** — is the business actually growing?
- **FCF / debt ratio** — can it survive a downturn?
- **EV/EBITDA + PEG** — is it reasonably valued for its growth?
- **Relative volume + beta** — is it liquid and tradeable enough?

**Missing for stock selection:**

| Metric | Why It Matters |
|---|---|
| Insider buying/selling | Smart money signal — insiders know more than anyone |
| Short interest % | High short interest = squeeze risk or fundamental concern |
| Institutional ownership % | Tells you if big money is in or out |
| Sector momentum rank | A strong stock in a weak sector still underperforms |
| Earnings surprise history | Stocks that consistently beat estimates tend to keep doing it |
| Revenue concentration | One customer = one risk |

---

### Layer 2 — Timing (WHEN to enter/exit)

This is where the triple-barrier ML pipeline fits. Once good stocks are selected, the model decides when to enter and exit based on technical patterns.


**Current model features (17 total):**

| Feature | Formula | Role |
|---|---|---|
| `adx_centered` | (ADX − 25) / 25 | Trend strength |
| `atr_pct` | ATR / price | Volatility regime |
| `earn_dist` ✅ | min(days_to_next_earnings, 90) / 90 | Earnings regime proximity |
| `ema21_50_ratio` | (EMA21 − EMA50) / EMA50 | Medium-term trend |
| `ema9_21_ratio` | (EMA9 − EMA21) / EMA21 | Short-term momentum |
| `ema9_dist` | (price − EMA9) / EMA9 | Mean reversion stretch |
| `high_52w_dist` ✅ | (price − 252bar_high) / price | Breakout / distance from peak |
| `keltner_pos` | (price − lower) / width | Channel position |
| `log_return_1` | log(close / prev_close) | 1-bar momentum |
| `log_return_5` | log(close / close[−5]) | 5-bar momentum |
| `pvt_5` | Σ log_return × vol_deviation over 5 bars | Price-volume agreement |
| `rsi_centered` | (RSI − 50) / 50 | Overbought/oversold |
| `spy_rs` | stock log_return − SPY log_return | Relative strength vs market |
| `supertrend_dist` | (price − supertrend) / ATR | Trend conviction |
| `vix_norm` | (VIX − 20) / 20 | Market fear context |
| `volume_ratio` | (vol / avg_vol_20) − 1 | Confirms breakouts — 0 = at average |
| `vwap_dist` ✅ | (price − VWAP_20) / price | Distance from institutional reference level |

✅ = newly added this session

**How cross-asset and event data gets injected (for real data):**
```python
# build_ext_data() in triple_barrier.py populates this automatically:
TripleBarrierTest._ext_data[timestamp_ms] = {
    "vix":          18.5,   # CBOE VIX level that bar (from yfinance ^VIX)
    "spy_rs":       0.003,  # stock log_return minus SPY log_return (from yfinance SPY)
    "days_to_earn": 0.22,   # min(days_to_next_earnings, 90) / 90 (from yfinance earnings_dates)
}
```
On synthetic data all three default to neutral — `vix_norm=0`, `spy_rs=0`, `earn_dist=1.0`.
For crypto tickers (BTC-USD etc.) earnings defaults to `1.0` since no calendar exists.

**Walk-forward validation** ✅ is now implemented as Phase 2b in the pipeline:
- Rolls a 60% train / 20% test / 10% step window across gathered data
- Reports accuracy + MCC per fold — catches overfitting to a single time window
- All folds must clear accuracy ≥ 60% and MCC ≥ 0.40 to pass

**All cross-asset and event features are now fully wired for real data.** `build_ext_data()` automatically downloads VIX, SPY, and earnings dates from yfinance and injects them per bar before gather/deploy.

---

### Layer 3 — Risk Management (HOW MUCH to bet)

Almost entirely missing. The current `go_long()` risks a flat $1,000 per trade regardless of account size or market conditions.

**What is needed:**
- Position sizing based on account % (1-2% risk per trade max)
- Max drawdown circuit breaker (stop all trading at -10% from peak)
- Correlation filter (no simultaneous longs on NVDA + AMD + AVGO — that is one bet, not three)
- Sector exposure caps (max 30% in any one sector)

---

## Concrete Build Phases

```
Phase 1 — Connect the pieces
  ├── stock_metrics.py scores & ranks a universe of 20-30 stocks
  ├── Top 10 get passed to the ML pipeline
  └── ML pipeline runs on real yfinance daily data for those 10

Phase 2 — Make the ML realistic
  ├── Add volume + VIX + SPY relative strength features (13 features total)
  ├── Add fees (0.1%) and slippage (0.05%) to backtest
  ├── Walk-forward validation instead of single split
  └── Switch to LightGBM (handles noisy real data better than Random Forest)

Phase 3 — Risk layer
  ├── Kelly/fixed-fraction position sizing
  ├── Max 5 concurrent positions
  ├── Drawdown circuit breaker
  └── Correlation filter between open positions

Phase 4 — Paper trade
  └── Alpaca paper trading API for 1-3 months before real capital
```

---

## Additional Features — Status

All originally planned ML features have been implemented:

| Feature | Status | Notes |
|---|---|---|
| Volume ratio | ✅ Done | `volume_ratio` — (vol / avg_vol_20) − 1 |
| VWAP distance | ✅ Done | `vwap_dist` — 20-bar rolling VWAP |
| Relative strength vs SPY | ✅ Done | `spy_rs` — via yfinance SPY feed |
| Days to earnings | ✅ Done | `earn_dist` — via yfinance earnings_dates |
| VIX level | ✅ Done | `vix_norm` — via yfinance ^VIX feed |
| 52-week high distance | ✅ Done | `high_52w_dist` — 252-bar rolling max |

---

## Realistic Performance Expectations

| Metric | Synthetic (current) | Real Market (realistic) |
|---|---|---|
| Accuracy | 99.7% | 55–65% |
| Win rate | 99.83% | 50–60% |
| Sharpe ratio | 22.84 | 0.8–1.5 |
| Annual return | +251% | 15–40% |

The synthetic results prove the pipeline works. Real markets are noisy — a Sharpe above 1.0 and consistent profitability after fees is a strong result in practice.

---

## Quick-Start Checklist

- [x] Replace synthetic candles with `yfinance` daily data
- [x] Add volume, VIX, SPY, VWAP, 52w-high, and earnings features (17 total)
- [x] Implement walk-forward validation
- [ ] Run `stock_metrics.py` on a 20-stock universe, filter top 10 by growth + FCF
- [ ] Add 0.1% fee + 0.05% slippage to `backtest()` in `jesse_lite/research.py`
- [ ] Fix entry price → use next-bar open, not same-bar close (eliminate look-ahead)
- [ ] Switch estimator from `RandomForestClassifier` to `LGBMClassifier`
- [ ] Add position sizing: `risk_amount = balance * 0.01 / stop_distance`
- [ ] Add drawdown circuit breaker: halt if equity drops 10% from peak
- [ ] Paper trade on Alpaca for 1-3 months
- [ ] Go live with small capital

---

*Based on the `triple_barrier.py` pipeline and `metrics/stock_metrics.py` scraper*
