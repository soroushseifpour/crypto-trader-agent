# Backtest Report Specification
> Generated after every backtest run into `metrics/` as CSV files.

---

## 1. `metrics/trades.csv`
**Purpose:** Complete record of every trade the model took — the raw material for all other analysis.

### Columns

| Column | Type | Description |
|---|---|---|
| `entry_time` | datetime | UTC timestamp when the trade was filled (next bar's open after the signal) |
| `exit_time` | datetime | UTC timestamp of the bar when stop or target was hit |
| `bars_held` | int | Number of 15M bars the position was open |
| `direction` | str | `long` or `short` |
| `entry_price` | float | Actual fill price including slippage |
| `exit_price` | float | Actual exit price including slippage (stop or target) |
| `stop_loss` | float | Stop price set at entry |
| `take_profit` | float | Target price set at entry |
| `qty` | float | Number of units (coins) traded |
| `size_mult` | float | Progressive sizing multiplier active at entry: `1.0`, `0.5`, or `0.25` |
| `gross_pnl` | float | PnL before fees |
| `fee` | float | Total fees paid (entry + exit, 0.10% per side) |
| `net_pnl` | float | Final PnL after fees (`gross_pnl - fee`) |
| `result` | str | `win` or `loss` |
| `balance_after` | float | Account balance immediately after this trade closed |
| `drawdown_at_entry_pct` | float | Drawdown from equity peak at the moment of entry (%) — shows what state the portfolio was in when the trade was placed |
| `prob_up_at_entry` | float | MetaTrader15M's `P(price goes up)` at the bar the signal fired |
| `prob_dn_at_entry` | float | MetaTrader15M's `P(price goes down)` at the bar the signal fired |
| `prob_neutral_at_entry` | float | MetaTrader15M's `P(neutral/sideways)` at the bar the signal fired |

### How to use for improvements
- Sort by `prob_up_at_entry` or `prob_dn_at_entry` and check if high-confidence trades have a better win rate than low-confidence ones. If yes, raise `ML_LONG_THRESHOLD` / `ML_SHORT_THRESHOLD` in `MetaTrader15M`.
- Compare `bars_held` for wins vs losses — if losses close faster than wins, your stop is too tight relative to ATR noise.
- Filter `size_mult == 0.5` or `0.25` rows and check their win rate — are you trading well or poorly when already in drawdown?
- `drawdown_at_entry_pct` near 0 on losing trades means losses happen from a healthy state, not just during recovery.

---

## 2. `metrics/feature_importance.csv`
**Purpose:** Ranks all features in all 3 models by how much they contributed to the Random Forest's decisions (sklearn `feature_importances_`). This directly answers "how useful was each metric."

### Columns

| Column | Type | Description |
|---|---|---|
| `model` | str | Which model this row belongs to: `TrendJudge4H`, `MomentumScout5M`, or `MetaTrader15M` |
| `feature` | str | Feature name exactly as it appears in `feature_names.pkl` |
| `importance` | float | Raw sklearn importance score (sum of all features in a model = 1.0) |
| `importance_pct` | float | Same value expressed as a percentage |
| `rank` | int | Rank within this model (1 = most important) |

### Features covered
- **TrendJudge4H (4H model):** ~17 candle-based features (ADX, ATR, EMA ratios, RSI, Supertrend, volume, etc.)
- **MomentumScout5M (5M model):** ~17 candle-based features (same family, tuned to 5M context)
- **MetaTrader15M (15M meta-model):** 17 candle-based features + 6 probability features injected from the sub-models (`prob_up_4h`, `prob_dn_4h`, `prob_neutral_4h`, `prob_up_5m`, `prob_dn_5m`, `prob_neutral_5m`)

### How to use for improvements
- If a feature has `importance < 0.01` (under 1%) across all 3 models, it is contributing almost nothing — consider replacing it with a stronger signal.
- If `prob_up_4h` / `prob_dn_4h` have near-zero importance in MetaTrader15M, the TrendJudge4H sub-model is not contributing to the final decision — the 4H regime signal is being ignored. Investigate why (check TrendJudge4H's own accuracy and MCC).
- If `prob_up_5m` / `prob_dn_5m` dominate MetaTrader15M's feature importance, the model is essentially just a 5M momentum follower — the 4H context is decorative and could be dropped or redesigned.
- Features like `rsi_centered`, `adx_centered`, `supertrend_dist` should appear near the top — if they don't, the model may be overfitting to noise features like `earn_dist` or `btc_rs`.

---

## 3. `metrics/monthly_pnl.csv`
**Purpose:** Month-by-month breakdown of performance. The primary tool for detecting overfitting and understanding when the strategy works vs when it breaks.

### Columns

| Column | Type | Description |
|---|---|---|
| `year` | int | Calendar year |
| `month` | int | Calendar month (1–12) |
| `n_trades` | int | Total trades opened that month |
| `wins` | int | Winning trades |
| `losses` | int | Losing trades |
| `win_rate` | float | `wins / n_trades` |
| `gross_profit` | float | Sum of all positive `gross_pnl` that month |
| `gross_loss` | float | Sum of all negative `gross_pnl` that month (as a negative number) |
| `total_fees` | float | Total fees paid that month |
| `net_pnl` | float | Net profit/loss for the month after fees |
| `profit_factor` | float | `gross_profit / abs(gross_loss)` — values above 1.0 mean the month was profitable. Below 1.0 means losses outweighed gains. |

### How to use for improvements
- Months with `profit_factor < 1.0` are losing months — identify their market regime (trending, ranging, crash) and see if a regime filter would have blocked them.
- If `n_trades` drops sharply in certain months, the VIX filter or daily-loss guard is blocking entries — check if those were actually bad months (correct behavior) or good months being filtered out (false positive).
- Consistent `profit_factor > 1.5` across most months is a good sign. Huge variation (e.g. +30% one month, -10% the next) suggests the model is too dependent on a specific market condition.

---

## 4. `metrics/win_loss_summary.csv`
**Purpose:** Side-by-side statistical comparison of all winning trades versus all losing trades. Shows whether the model's losses and wins have the shape you expect from the risk management design.

### Columns

| Column | Type | Description |
|---|---|---|
| `result` | str | `win` or `loss` |
| `count` | int | Number of trades in this group |
| `avg_net_pnl` | float | Average net PnL per trade |
| `max_net_pnl` | float | Largest single trade result |
| `min_net_pnl` | float | Smallest (worst) single trade result |
| `total_net_pnl` | float | Sum of all net PnL in this group |
| `total_fees` | float | Total fees paid across all trades in this group |
| `avg_bars_held` | float | Average number of 15M bars the position was open |
| `avg_prob_confidence` | float | Average of the dominant probability (max of `prob_up` or `prob_dn`) at entry — how confident was the model when it placed these trades |
| `avg_size_mult` | float | Average position sizing multiplier — were these trades placed at full size or reduced size |

### How to use for improvements
- `avg_bars_held` for losses should ideally be **shorter** than for wins (losses cut quickly, winners run). If losses have longer `avg_bars_held`, the stop placement may be too wide and letting bad trades drag.
- `avg_prob_confidence` on losses vs wins: if losses have nearly the same confidence as wins, the ML signal is weak and the threshold should be raised. A meaningful gap (e.g. wins at 0.62 vs losses at 0.47) confirms the threshold is working.
- `total_fees` on losses relative to `total_net_pnl` on losses: if fees are a large fraction of total losses, reducing trade frequency (stricter entry filter) could improve net results.
- `avg_size_mult` near `0.5` on losses means many losses happen while the system is already in a drawdown — the progressive sizing is working correctly (smaller bets when already hurt).

---

## 5. `metrics/equity_curve.csv`
**Purpose:** Account balance and drawdown snapshot at every trade close. Used to visualize the shape of the equity curve and pinpoint exactly when and how deep each drawdown was.

### Columns

| Column | Type | Description |
|---|---|---|
| `trade_n` | int | Sequential trade number (1-indexed) |
| `timestamp` | datetime | UTC time the trade closed |
| `balance` | float | Account balance after this trade |
| `peak_balance` | float | Highest balance ever reached up to this point |
| `drawdown_pct` | float | `(peak_balance - balance) / peak_balance × 100` — current drawdown from the peak |
| `size_mult_active` | float | The progressive sizing multiplier that was active when this trade was entered (`1.0`, `0.5`, or `0.25`) |
| `result` | str | `win` or `loss` — the trade that just closed |

### How to use for improvements
- Plot `balance` over `timestamp` to see the equity curve shape. A smooth upward curve with shallow dips is ideal. A staircase pattern (long flat periods) means the model stops trading for extended stretches (VIX filter or daily-loss guard firing too often).
- The deepest `drawdown_pct` rows reveal the worst losing streaks — cross-reference those timestamps against `monthly_pnl.csv` to identify which market regimes cause them.
- When `size_mult_active` drops to `0.5` or `0.25`, check whether the `result` column on subsequent rows shifts toward `loss` or `win` — if wins increase when size is reduced (less pressure / better entries), that is expected. If losses continue at the same rate, the progressive sizing is reducing reward without reducing risk.
- A `drawdown_pct` that never exceeds 5% confirms the Layer 3 guards are functioning. If it regularly hits 8–12%, the `CONSEC_LOSS_PAUSE` or `DAILY_LOSS_LIMIT` thresholds may need tightening.

---

## Output Location

All files are written to the `metrics/` directory at the end of every backtest run:

```
metrics/
  trades.csv
  feature_importance.csv
  monthly_pnl.csv
  win_loss_summary.csv
  equity_curve.csv
```

Feature importance is read from the already-trained model artifacts (`strategies/*/model.pkl`) — no re-training is required to regenerate it.
