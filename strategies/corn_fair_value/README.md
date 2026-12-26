# Corn fair value

An estimated corn price from wheat and soybeans for the terminal, and a corn trade only if the gap to it predicts corn.

## 0. Hypothesis (written 2026-12-01, before any corn + beans result)
- **Thesis:** corn sits between wheat (feed substitution) and soybeans (acreage competition). A Kalman fit of corn on
  wheat and beans gives a fair value; when corn strays from it, corn moves back.
- **Why it should pay:** short-term flow in one market (fund rolls, spread trades, news on one crop) moves corn away
  from what its neighbours imply; the gap closes as the flow passes.
- **Known against it (corn_reverse.py, wheat-corn folder, 2026-12-01):** corn priced from WHEAT alone had no outright
  edge (+0.32 c after a trigger vs 0.35 c cost); at wheat's triggers wheat did all the closing, corn moved slightly
  away (corn leads wheat). Most of the IC was corn reverting to its own recent average; wheat added IC 0.01 (t 0.3).
- **Kill criteria (for the TRADE; the fair value goes on the terminal either way):** the Kalman gap adds no IC over
  corn's own recent average (t < 2), or triggers do not clear 1.4 ticks round trip in walk-forward.

## Data
- Development Jul 2020 - Dec 2024; holdout 2025 (sealed). Soybeans exist only to Dec 2025, so no 2026 here.
- Bars, roll cuts and soybeans from `strategies/wheat_corn_lag` (`load_bars`): one checked pipeline, not two.

## Steps
| Step | What | Pass when |
|---|---|---|
| 1. Data | `python -m strategies.corn_fair_value.strategy` | coverage, cuts and alignment look right |
| 2. Kalman tuning | fair value of corn on wheat + beans | gap stationary, fit stable, settings on a plateau |
| 3. IC | gap vs corn forward returns | adds IC over corn's own reversion (t >= 2) |
| 4. Entry triggers | walk-forward (`validate.py`) | every gate in `config.yaml` passes |
| 5. Holdout (once) | `holdout.py` | close to the walk-forward OOS |

## Log
| Date | Run | Change | Result |
|---|---|---|---|
| 2026-12-01 | - | folder from the template; holdout 2025 chosen by the trader | - |
