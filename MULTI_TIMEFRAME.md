# Multi-Timeframe Architecture
**Crypto Trader Agent**
**Date:** 2026-04-06

---

## The Core Idea

Three timeframes. One executes, two assist.

```
5-minute bars  → entry precision  (is momentum building RIGHT NOW?)
15-minute bars → trade execution  (signal + entry + exit)
4-hour bars    → trend filter     (are we going WITH the big trend?)
```

You only **trade** on 15M. The other two answer questions before each entry:

- **4H asks:** "Is the macro trend in my favor?" — filters out bad trades
- **5M asks:** "Is micro momentum confirming?" — times the entry better

A long signal on 15M that goes AGAINST the 4H trend is a low-quality signal.
A long signal on 15M WITH the 4H trend AND confirmed by 5M momentum is
the highest-quality signal the system can generate.

---

## How Many Models Get Trained

**Three models. Each trained independently on its own timeframe.**

```
Model 1 — 4H  "The Trend Judge"
  Trained on 4-hour candles
  Predicts: +1 (bullish regime), 0 (sideways), -1 (bearish regime)
  Output: prob_up_4h, prob_dn_4h

Model 2 — 5M  "The Momentum Scout"
  Trained on 5-minute candles
  Predicts: +1 (momentum building), 0 (neutral), -1 (fading)
  Output: prob_up_5m, prob_dn_5m

Model 3 — 15M  "The Trader" (meta-model)
  Trained on 15-minute candles
  Features: its own 15M technical indicators
           + prob_up_4h, prob_dn_4h  (from Model 1)
           + prob_up_5m, prob_dn_5m  (from Model 2)
  Predicts: +1 (enter long), 0 (stay flat), -1 (enter short)
  This is the ONLY model that opens trades.
```

This architecture is called **model stacking** (or hierarchical ML). The 15M
meta-model doesn't just see price data — it sees what two other trained models
think about the macro trend and the micro momentum simultaneously.

---

## Why This Works

Each model specializes in its own regime:

| Model | Sees | Learns |
|---|---|---|
| 4H | Long swings, multi-day trends | When the macro direction is reliable |
| 5M | Micro bursts, order flow | When momentum is about to accelerate |
| 15M meta | Everything | When ALL signals agree → highest confidence |

The 15M model doesn't need to "figure out" the 4H trend from 15M candles.
It receives that judgment directly as a probability from a model specifically
trained to detect 4H trends. This is a cleaner signal than trying to infer
long-term context from short-term data.

---

## Training Pipeline (3 phases)

```
Phase A — Train Model 1 (4H)
  ├── Download 4H candles from Binance (ccxt)
  ├── Label with triple-barrier (vertical_barrier = 6 bars = ~1 day)
  ├── Train Random Forest on 4H features
  └── Save model_4h.pkl

Phase B — Train Model 2 (5M)
  ├── Download 5M candles from Binance (ccxt)
  ├── Label with triple-barrier (vertical_barrier = 12 bars = ~1 hour)
  ├── Train Random Forest on 5M features
  └── Save model_5m.pkl

Phase C — Train Model 3 (15M meta)
  ├── Download 15M candles from Binance (ccxt)
  ├── For each 15M bar:
  │     run Model 1 on aligned 4H candles → get prob_up_4h, prob_dn_4h
  │     run Model 2 on aligned 5M candles → get prob_up_5m, prob_dn_5m
  │     append these as features to the 15M feature vector
  ├── Label with triple-barrier (vertical_barrier = 20 bars = ~5 hours)
  ├── Train Random Forest on 15M features + 4H probs + 5M probs
  └── Save model_15m.pkl  ← this is the trading model

Deploy
  ├── Load all 3 models
  ├── At each new 15M bar:
  │     compute 4H probs using model_4h
  │     compute 5M probs using model_5m
  │     compute 15M features + append 4H/5M probs
  │     model_15m.predict() → trade decision
  └── Execute via backtest engine (fees, sizing, circuit breaker, etc.)
```

---

## Features per Model

### Model 1 — 4H features (~17 features, same set as current daily model)

| Feature | Formula |
|---|---|
| adx_centered | (ADX − 25) / 25 |
| atr_pct | ATR / price |
| ema21_50_ratio | (EMA21 − EMA50) / EMA50 |
| ema9_21_ratio | (EMA9 − EMA21) / EMA21 |
| ema9_dist | (price − EMA9) / EMA9 |
| keltner_pos | (price − lower) / width |
| log_return_1 | log(close / prev_close) |
| log_return_5 | log(close / close[−5]) |
| pvt_5 | price-volume trend, 5 bars |
| rsi_centered | (RSI − 50) / 50 |
| supertrend_dist | (price − supertrend) / ATR |
| vix_norm | (VIX − 20) / 20 |
| volume_ratio | (vol / avg_vol_20) − 1 |
| vwap_dist | (price − VWAP_20) / price |
| high_52w_dist | (price − 52w_high) / price |
| btc_rs | 0 for BTC (self-benchmark) |
| earn_dist | 1.0 (crypto, no earnings) |

### Model 2 — 5M features (focused on micro momentum)

| Feature | Formula | Why on 5M |
|---|---|---|
| rsi_centered | (RSI − 50) / 50 | Micro overbought/oversold |
| log_return_1 | log(close / prev_close) | 5M bar momentum |
| log_return_3 | log(close / close[−3]) | 15-min momentum from 5M view |
| volume_ratio | (vol / avg_vol_20) − 1 | Volume burst detection |
| pvt_3 | price-volume trend, 3 bars | Confirms micro move |
| ema9_dist | (price − EMA9) / EMA9 | Stretched vs EMA on 5M |
| atr_pct | ATR / price | Micro volatility regime |
| keltner_pos | (price − lower) / width | Breakout detection |
| vwap_dist | (price − VWAP_20) / price | Distance from 5M VWAP |

### Model 3 — 15M meta features

All 17 existing 15M features, plus:

| Extra feature | Source | Meaning |
|---|---|---|
| `prob_up_4h` | Model 1 output | 4H thinks price will go up |
| `prob_dn_4h` | Model 1 output | 4H thinks price will go down |
| `prob_neutral_4h` | Model 1 output | 4H sees sideways / no trend |
| `prob_up_5m` | Model 2 output | 5M momentum is bullish |
| `prob_dn_5m` | Model 2 output | 5M momentum is bearish |
| `prob_neutral_5m` | Model 2 output | 5M is flat |

**Total 15M meta features: 17 + 6 = 23 features**

---

## Data Requirements

| Timeframe | Source | History available | Min needed |
|---|---|---|---|
| 4H | ccxt + Binance | 7+ years | 1 year (2,190 bars) |
| 15M | ccxt + Binance | 7+ years | 1 year (26,280 bars) |
| 5M | ccxt + Binance | 7+ years | 6 months (52,560 bars) |

**Why not yfinance for intraday?**
yfinance only provides 60 days of 5M and 15M data. That produces ~300 training
samples after warmup — too few for reliable ML. Binance via `ccxt` has the full
history going back to 2017 with no limits.

```bash
pip install ccxt
```

```python
import ccxt

exchange = ccxt.binance({"enableRateLimit": True})

# Fetch with pagination (1000 bars per request)
def fetch_all_ohlcv(symbol, timeframe, since_ms):
    all_bars = []
    while True:
        bars = exchange.fetch_ohlcv(symbol, timeframe, since=since_ms, limit=1000)
        if not bars: break
        all_bars.extend(bars)
        since_ms = bars[-1][0] + 1
    return all_bars

bars_4h  = fetch_all_ohlcv("BTC/USDT", "4h",  since_ms=...)
bars_15m = fetch_all_ohlcv("BTC/USDT", "15m", since_ms=...)
bars_5m  = fetch_all_ohlcv("BTC/USDT", "5m",  since_ms=...)
```

---

## Timeframe Alignment

At each 15M bar, you need the corresponding 4H and 5M bars. Alignment by
timestamp:

```
15M bar at 14:00
  → 4H bar covering 12:00–16:00  (the 4H bar that contains 14:00)
  → 5M bars 13:55, 14:00         (the last 2 complete 5M bars before 14:00)
```

Rule: always use the **last completed** bar on each timeframe — never the
still-forming bar. This avoids look-ahead within the bar itself.

---

## Deployment Flow (live or backtest)

```
New 15M bar closes at 14:15
│
├── Step 1: Align timeframes
│     4H bar = the 12:00–16:00 4H bar (closed at 12:00, currently forming)
│     5M bars = last N completed 5M bars ending at 14:15
│
├── Step 2: Run Model 1 on 4H candles
│     → prob_up_4h = 0.71, prob_dn_4h = 0.12, prob_neutral = 0.17
│
├── Step 3: Run Model 2 on 5M candles
│     → prob_up_5m = 0.65, prob_dn_5m = 0.18, prob_neutral = 0.17
│
├── Step 4: Build 15M feature vector
│     [17 technical features] + [prob_up_4h, prob_dn_4h, prob_neutral_4h,
│                                 prob_up_5m, prob_dn_5m, prob_neutral_5m]
│
├── Step 5: Run Model 3 (15M meta)
│     → prob_long = 0.68  ← above 0.45 threshold AND > prob_short × 1.2
│     → ENTER LONG
│
└── Step 6: Risk management layer
      → check VIX, daily loss, streak, circuit breaker
      → size position: 1% of balance / stop_distance
      → queue pending order for NEXT bar's open
```

---

## Vertical Barrier Calibration

Each model needs a vertical barrier appropriate to its timeframe:

| Model | Timeframe | Vertical barrier | Hold time |
|---|---|---|---|
| Model 1 (4H) | 4 hours/bar | 6 bars | ~24 hours |
| Model 2 (5M) | 5 min/bar | 12 bars | ~1 hour |
| Model 3 (15M) | 15 min/bar | 20 bars | ~5 hours |

---

## Implementation Order

```
Step 1   Set up ccxt + Binance data fetcher
          └── fetch_all_ohlcv() with pagination

Step 2   Train Model 1 (4H)
          └── Adapt existing pipeline to 4H bars
          └── Save model_4h.pkl + scaler_4h.pkl + features_4h.pkl

Step 3   Train Model 2 (5M)
          └── Adapt pipeline to 5M bars
          └── Save model_5m.pkl + scaler_5m.pkl + features_5m.pkl

Step 4   Build meta-features
          └── For each 15M bar, run Model 1 + Model 2 → append probs

Step 5   Train Model 3 (15M meta)
          └── 23-feature training set (17 + 6 prob columns)
          └── Save model_15m.pkl

Step 6   Deploy backtest
          └── All 3 models loaded, full risk management active

Step 7   Paper trade (Binance testnet or Alpaca)
          └── 60–90 days before real capital
```

---

## What Changes in the Codebase

| File | Change |
|---|---|
| `triple_barrier.py` | Add ccxt fetcher, 3-phase training orchestration |
| `strategies/TripleBarrierTest/__init__.py` | Add 4H + 5M prob features to `ml_features()` |
| `jesse_lite/research.py` | Support multi-model loading in deploy mode |
| `strategies/TripleBarrierTest/` | Save 3 model artifacts instead of 1 |

---

## Current vs Target State

| | Current | Target (MTF) |
|---|---|---|
| Models | 1 (15M daily) | 3 (4H + 5M + 15M meta) |
| Features | 17 | 17 + 6 = 23 |
| Data source | yfinance (daily) | ccxt + Binance (intraday) |
| Training samples | ~400 | 4H: ~2,000 / 5M: ~10,000 / 15M: ~8,000 |
| Trade timeframe | Daily bars | 15-minute bars |
| Avg hold time | ~20 days | ~5 hours |

---

*Crypto Trader Agent — Multi-Timeframe ML Architecture*
