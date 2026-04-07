# Crypto Trader Agent

A multi-timeframe machine learning trading system for Bitcoin (and other crypto pairs) built on a stacked 3-model architecture. Trains on Binance historical data, applies triple-barrier labeling, and backtests with realistic risk management.

---

## How It Works

Three models are trained independently and stacked together:

```
TrendJudge4H      — trained on 4-hour candles
                    predicts macro regime: bullish / sideways / bearish

MomentumScout5M   — trained on 5-minute candles
                    predicts micro momentum: building / neutral / fading

MetaTrader15M     — trained on 15-minute candles
                    features: 17 technical indicators
                            + probabilities from TrendJudge4H
                            + probabilities from MomentumScout5M
                    makes the actual trade decision (+1 long / 0 flat / -1 short)
```

The 15M model does not need to guess the macro trend from short-term data — it receives that judgment directly as a probability from a model trained specifically for 4H trend detection. This is called **model stacking**.

---

## Features

- **Triple-barrier labeling** — labels each bar based on which barrier is hit first: profit target (+1), stop-loss (-1), or time expiry (0)
- **Binance data via ccxt** — unlimited intraday history (4H / 15M / 5M) with disk caching so data is only downloaded once
- **3-layer risk management** — position sizing, session limits, portfolio-level circuit breaker
- **Look-ahead-free backtest** — signals fire at bar close, fill at next bar open
- **Walk-forward validation** — rolling train/test windows to avoid overfitting

### Risk Management

| Layer | Rule | Default |
|---|---|---|
| Position | Fixed-fraction sizing: 1% of balance per trade | `risk_pct = 0.01` |
| Position | Hard cap: no single trade > 5% of balance | `max_pos_size_pct = 0.05` |
| Position | Fees + slippage on every fill | 0.10% + 0.05% |
| Session | Pause entries after 3 consecutive losses | `consec_loss_pause = 3` |
| Session | No new entries if daily loss exceeds 3% | `daily_loss_limit = 0.03` |
| Portfolio | Scale position size down as drawdown grows | x1.0 / x0.5 / x0.25 |
| Portfolio | Halt all trading if equity drops 15% from peak | `max_dd_pct = 0.15` |
| Portfolio | Skip entries when VIX > 35 (market panic) | `vix_filter = 35.0` |

---

## Project Structure

```
crypto-trader-agent/
│
├── crypto_trader.py              # Main entry point — 3-phase pipeline + backtest
│
├── data/
│   ├── fetcher.py                # ccxt Binance downloader with disk caching
│   └── cache/                    # Downloaded candles saved here as .npy files
│
├── strategies/
│   ├── TrendJudge4H/             # 4H macro trend model (17 features)
│   ├── MomentumScout5M/          # 5M micro momentum model (9 features)
│   └── MetaTrader15M/            # 15M meta-trader (23 features = 17 + 6 probs)
│
├── jesse_lite/
│   ├── research.py               # gather / train / backtest / MTF helpers
│   ├── strategies.py             # Strategy base class
│   └── indicators.py             # Technical indicators (ATR, RSI, EMA, etc.)
│
├── MULTI_TIMEFRAME.md            # Architecture documentation
└── RISK_MANAGEMENT.md            # Risk management documentation
```

---

## Prerequisites

```bash
pip install ccxt scikit-learn numpy
```

No Jesse installation required — this project uses a self-contained `jesse_lite` engine.

---

## Steps to Run

### 1. Clone the repository

```bash
git clone https://github.com/soroushseifpour/crypto-trader-agent.git
cd crypto-trader-agent
```

### 2. Install dependencies

```bash
pip install ccxt scikit-learn numpy
```

### 3. Run the full pipeline

```bash
python crypto_trader.py --mode train
```

This will:
1. Download 4H, 15M, and 5M candles from Binance and cache them to `data/cache/`
2. **Phase A** — train `TrendJudge4H` on 4H bars
3. **Phase B** — train `MomentumScout5M` on 5M bars
4. **Phase C** — compute sub-model probabilities, inject them as features, train `MetaTrader15M`
5. Run a backtest and print results

> **First run:** ~7 minutes for data download (420,000+ bars across 3 timeframes).
> **All subsequent runs:** data loads from cache in seconds.

### 4. Run backtest only (after models are trained)

```bash
python crypto_trader.py --mode backtest
```

### 5. Check how many bars were downloaded

```bash
python crypto_trader.py --mode data
```

### 6. Re-download fresh data from Binance

```bash
python crypto_trader.py --mode train --refresh-cache
```

---

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `--mode` | `train` | `train` = full pipeline, `backtest` = deploy only, `data` = download summary |
| `--symbol` | `BTC/USDT` | Any Binance pair, e.g. `ETH/USDT` |
| `--start` | `2022-01-01` | Start date for historical data download |
| `--balance` | `10000` | Starting capital for the backtest |
| `--refresh-cache` | off | Force fresh download from Binance, overwrite cache |

---

## Reading the Results

```
--- Performance
  Total trades               ...
  Win rate                   ...
  Net profit                 $...
  Sharpe ratio               ...
  Max drawdown               ...%

--- Risk events
  Circuit breaker            not triggered / HIT
  Bars skipped (VIX)         N
  Bars paused (daily limit)  N
  Bars paused (consec loss)  N
```

| Metric | Healthy | Red flag |
|---|---|---|
| MCC (printed during training) | > 0.10 | less than 0 means model predicts no better than chance |
| Win rate | 45-60% | less than 40% |
| Sharpe ratio | > 0.5 | less than 0 |
| Max drawdown | < 15% | 15% = circuit breaker fires |

---

## Architecture Docs

- [`MULTI_TIMEFRAME.md`](MULTI_TIMEFRAME.md) — full explanation of the 3-model stacked architecture
- [`RISK_MANAGEMENT.md`](RISK_MANAGEMENT.md) — all risk management layers and parameter reference

---

## License

MIT
