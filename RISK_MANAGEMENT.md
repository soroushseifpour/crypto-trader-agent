# Crypto Trader Agent — Risk Management

**Implemented in:** `jesse_lite/research.py` → `backtest()`
**Date:** 2026-04-06

---

## Overview

Three layers of risk management are active on every backtest and live run.
They work together: Layer 1 controls each trade, Layer 2 controls each session,
Layer 3 controls the full portfolio over time.

```
Every bar
  └── Layer 3: Is circuit breaker hit? → halt forever
       └── Layer 3: Is VIX > 35? → skip entry
            └── Layer 2: Is day loss > 3%? → skip entry today
                 └── Layer 2: Are we in a streak pause? → skip entry
                      └── Layer 1: Size the trade correctly → enter
```

---

## Layer 1 — Position Level

Controls how each individual trade is sized and executed.

### Look-ahead fix
Signal fires at bar N's **close** → fills at bar N+1's **open**.

The original code entered at the same close price used to make the decision —
that is look-ahead bias. Real trading cannot enter at the price you observe;
you enter at the next available price (next bar's open).

### Fees
| Parameter | Value | Meaning |
|---|---|---|
| `fee_pct` | `0.001` | 0.10% per side (Binance maker/taker) |

Applied to **both legs** (entry + exit):
```
fee = (entry_price + exit_price) × qty × fee_pct
net_pnl = gross_pnl − fee
```
A round trip costs ~0.20% of position value.

### Slippage
| Parameter | Value | Meaning |
|---|---|---|
| `slippage` | `0.0005` | 0.05% on each fill |

Applied in the unfavorable direction on every fill:
- Long entry / short exit: price × (1 + 0.05%)
- Short entry / long exit: price × (1 − 0.05%)

### Fixed-fraction position sizing
| Parameter | Value | Meaning |
|---|---|---|
| `risk_pct` | `0.01` | Risk 1% of current balance per trade |

```
qty = (balance × risk_pct × size_multiplier) / stop_distance
```

The stop_distance is the ATR-based barrier distance (`max(ATR×2, price×1%)`).
When ATR is wide (volatile market), qty is smaller. When ATR is tight (calm
market), qty is larger. This automatically scales with regime.

### Hard position size cap
| Parameter | Value | Meaning |
|---|---|---|
| `max_pos_size_pct` | `0.05` | No single trade can exceed 5% of balance |

```
qty = min(qty, (balance × 0.05) / fill_price)
```

Prevents the 1% rule from over-sizing when stop_distance is unusually tight.

---

## Layer 2 — Session Level

Controls entries within a single trading session (day or streak).
These rules do not close open positions — they only block new entries.

### Consecutive loss pause
| Parameter | Value | Meaning |
|---|---|---|
| `consec_loss_pause` | `3` | After 3 losses in a row, pause |
| `pause_bars` | `2` | Skip the next 2 entry signals |

When the model generates 3 consecutive losing trades, something has changed —
either the market regime has shifted or the model is in a bad patch. Pausing
2 bars prevents chasing losses while the regime settles.

The counter resets to 0 on any winning trade.

```
Losses: L L L → pause 2 bars → resume
Losses: L W L L L → pause 2 bars → resume   (win resets the streak)
```

### Daily loss limit
| Parameter | Value | Meaning |
|---|---|---|
| `daily_loss_limit` | `0.03` | Pause entries if day loss ≥ 3% |

At the start of each day, the opening balance is recorded. If the balance
drops 3% or more from that level during the day, no new entries are taken
for the rest of that day.

```
Day opens at $10,000
Balance drops to $9,700 (−3%) → pause entries for today
Next day: limit resets, full trading resumes
```

---

## Layer 3 — Portfolio Level

Controls the overall portfolio across time. These are the strongest signals
that something is wrong and trading should stop or scale back.

### Progressive position sizing
As drawdown from the equity peak increases, position size is automatically
reduced before the circuit breaker is reached.

| Drawdown from peak | Size multiplier | Effective risk per trade |
|---|---|---|
| < 5% | ×1.00 | 1.0% of balance |
| 5% – 10% | ×0.50 | 0.5% of balance |
| 10% – 15% | ×0.25 | 0.25% of balance |
| ≥ 15% | **HALT** | circuit breaker fires |

This means the system automatically de-risks before it hits the hard stop.
By the time the circuit breaker fires, it has already been trading at 25%
of normal size for 5% of the drawdown range.

### Drawdown circuit breaker (hard halt)
| Parameter | Value | Meaning |
|---|---|---|
| `max_dd_pct` | `0.15` | Halt all trading if equity drops 15% from peak |

Once triggered, no more trades are opened for the rest of the backtest/session.
The system prints a warning and records `circuit_breaker_hit = True` in metrics.

15% is appropriate for crypto — it is more volatile than stocks. For a $10,000
account, this means trading halts after a $1,500 loss from the equity high.

### VIX filter
| Parameter | Value | Meaning |
|---|---|---|
| `vix_filter` | `35.0` | Skip new entries when CBOE VIX > 35 |

VIX measures implied volatility in the S&P 500 options market. When it exceeds
35, the market is in a fear/panic regime. Crypto correlates strongly with
equities in these periods, and ML models trained on normal regimes perform
poorly during panic selling.

```
VIX 20 → normal   → entries allowed
VIX 30 → elevated → entries allowed (model handles via vix_norm feature)
VIX 36 → panic    → entries blocked  (hard filter)
VIX 50 → crisis   → entries blocked
```

Note: VIX only blocks **new entries** — open positions are not force-closed.

---

## Parameter Reference

All parameters are passed to `backtest()` and have defaults matching the table below.

| Parameter | Default | Layer | Description |
|---|---|---|---|
| `fee_pct` | `0.001` | 1 | Fee per side (0.10%) |
| `slippage` | `0.0005` | 1 | Slippage per fill (0.05%) |
| `risk_pct` | `0.01` | 1 | Risk per trade (1% of balance) |
| `max_pos_size_pct` | `0.05` | 1 | Max single position (5% of balance) |
| `consec_loss_pause` | `3` | 2 | Losses before streak pause triggers |
| `pause_bars` | `2` | 2 | Bars to skip after streak pause |
| `daily_loss_limit` | `0.03` | 2 | Daily loss % to pause entries |
| `max_dd_pct` | `0.15` | 3 | Drawdown % to trigger circuit breaker |
| `vix_filter` | `35.0` | 3 | VIX level to block new entries |

Override any parameter per run:
```python
result = backtest(
    ...,
    risk_pct          = 0.005,   # more conservative: 0.5% per trade
    vix_filter        = 30.0,    # tighter VIX gate
    daily_loss_limit  = 0.02,    # tighter daily loss: 2%
)
```

---

## What is NOT yet implemented

| Feature | Description | Priority |
|---|---|---|
| Max concurrent positions | Cap open positions at 3 when scanning multiple assets | High — needed before multi-ticker |
| Correlation filter | Don't hold BTC + ETH simultaneously (>0.8 correlation) | High — needed before multi-ticker |
| Trailing stop | Move stop-loss to breakeven after X% profit | Medium |
| Weekly close avoidance | Avoid entering near Sunday UTC close (crypto volatility spike) | Low |
| Funding rate filter | Skip longs when perpetual futures funding rate is high | Low |

---

## Backtest output — risk metrics

After each run, the results table shows risk events alongside performance:

```
─── Performance
Total trades               ...
Win rate                   ...
Net profit                 ...
Sharpe ratio               ...
Max drawdown               ...

─── Risk events
Circuit breaker            not triggered / HIT
Bars skipped (VIX)         N   ← bars where VIX > 35 blocked an entry
Bars paused (daily)        N   ← bars blocked by daily loss limit
Bars paused (streak)       N   ← bars skipped during consecutive loss pause

─── Execution
Fees                       0.10%/side
Slippage                   0.05%/fill
Position sizing            1% balance / stop_dist  (max 5%)
Progressive sizing         ×0.5 at DD>5%  ×0.25 at DD>10%
Entry timing               next-bar open  (look-ahead free)
VIX filter                 no new entries if VIX > 35
Daily loss limit           pause if day loss > 3%
Streak pause               skip 2 signals after 3 losses
```

---

*Crypto Trader Agent — `jesse_lite/research.py`*
