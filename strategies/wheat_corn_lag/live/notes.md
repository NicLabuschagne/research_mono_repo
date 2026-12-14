# Wheat-corn anchored: notes

Edit this file freely: the terminal's Notes tab re-reads it on every refresh.

## Working the position (candidate execution rule, NOT the baseline)

The signal and the forward ledger stay the plain anchored rule. This is how to *work* its positions.

- **Single lot:** hold it to the model's exit. Do not trim.
- **2+ lots on and ctx <= 0.25** (gap near fair value) at a bar's close: **trim to flat** at the next open.
- **After a trim, ctx >= 0.9** at a bar's close: **re-add 1 lot** at the next open (once per trim, max 3 lots).
- Model entries are still taken while fewer than 3 lots are on. Everything exits at the model's exit.

ctx = the terminal's ctx: |fast gap| percentile vs the previous 20 sessions.

**Shadow tracked live** (from 2026-12-03): the engine runs this rule on every forward position next to holding it.
Card line "working (shadow)" = lots it holds now and any TRIM / RE-ADD at the next open; History / Tear sheet panel
"working (shadow)"; closed positions appended once to `forward_ledger/working_shadow.csv`. Code: `live/working.py`.
Known cost: trimming to flat also sells the cheapest lot (25 Nov: worked +35.4 c vs held +47.5 c).

### Evidence (development 2020-2025, 310 positions, in-sample, 2026-12-03)

| | hold | 2+ lots: trim to 0, re-add 0.9 |
|---|---|---|
| Sharpe (daily mark-to-market) | 1.56 | **1.71** |
| net per position | 5.02 c | 4.87 c |
| worst 10% heat (position MAE) | -42.1 c | **-34.6 c** |
| max drawdown | -180 c | **-148 c** |

- Better Sharpe in 4 of 6 years; mostly the same mean P&L with smaller daily swings.
- Caveats: best of 7 variants tried on the same data; +0.15 Sharpe is inside the noise (about +/-0.4 over 6 years).
  Did NOT pass the pre-set "beats holding" test (net 0.15 c lower).
- It does NOT cut the worst case (-130 c): those gaps never came back, so no trim fired. Only a stop or a
  stacking cap limits that.
- Re-add 0.8 instead of 0.9: about the same (Sharpe 1.70, drawdown -140 c).

Source: `python -m strategies.wheat_corn_lag.work_positions`

## What ctx is and is not

- ctx is a **rank**, not a distance: 0.5 = a typical-size gap, not halfway to fair value. Last 20 sessions:
  ctx 0.25 ~ 1.2 c, 0.5 ~ 2.4 c, 0.75 ~ 4.5 c, 0.9 ~ 6.5 c of |gap|.
- ctx ignores the side: an overshoot past fair value makes it rise again.
- ctx 20 moves almost exactly with the signal's |z| (rank corr 0.91): mostly the same information.
- Higher ctx at entry did **not** mean less heat (MAE flat across thirds), but did mean a bigger payoff:
  top third (ctx >= 0.89) netted ~5.0 c vs ~2.3 c (`python -m strategies.wheat_corn_lag.ctx_window_mae`).
- "% to fair value" on the chart = 1 - gap now / gap at the signal: the actual share of the move done.

## Heat to remember

- Per-entry MAE understates heat: stacked positions sum. Development median whole-position MAE:
  1 lot -4.5 c, 2 lots -16 c, 3 lots -30 c (3-lot positions netted slightly negative held statically).
