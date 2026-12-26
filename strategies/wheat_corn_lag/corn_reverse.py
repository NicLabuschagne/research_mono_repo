"""
corn_reverse.py
---------------
Layer 1 look (2026-12-01, development data only, holdout untouched): can the anchored fair value be turned around
to price CORN from wheat? Same settings as anchored_rule (memory 1.5, beta and z windows 20 sessions, same roll mask).

    python -m strategies.wheat_corn_lag.corn_reverse

Fixed before the run:
  1. IC: Spearman(z, the leg's forward log return) per month at 1..71 bars, t = mean / sd * sqrt(months).
     z + = the leg is cheap vs its fair value, so a leg that moves back to fair value gives IC > 0.
  2. Who closes: at each first crossing of |z_wheat| >= 1.0, the spread's move over h bars split into
     wheat's part (side x d log W) and corn's part (-side x beta x d log C). Corn share > ~30% = corn helps close.
  3. Cents: mean move of each leg after its own model's trigger, vs the 0.35 c round-trip cost.
"""
import io
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

from strategies.wheat_corn_lag.anchored_rule import anchored_gap, anchored_signal
from strategies.wheat_corn_lag.features import BARS_PER_SESSION, change_ahead, rolling_stats
from strategies.wheat_corn_lag.kalman_rule import TICK_CENTS, kalman_signal, make_kalman_evaluator
from strategies.wheat_corn_lag.strategy import load

HORIZONS = [1, 2, 4, 8, 16, 32, 71]
SPLIT_HORIZONS = [4, 16, 71]


def swap_legs(bars: pd.DataFrame) -> pd.DataFrame:
    """Corn in wheat's columns and wheat in corn's: the same code then prices corn from wheat."""
    pairs = {"W": "C", "log_w": "log_c", "ret_w": "ret_c"}
    return bars.rename(columns={**pairs, **{v: k for k, v in pairs.items()}})


def first_crossings(z: pd.Series, level: float) -> pd.Series:
    """+1 where z rises through +level, -1 where it falls through -level, else 0."""
    before = z.shift(1)
    return pd.Series(np.where((before < level) & (z >= level), 1, np.where((before > -level) & (z <= -level), -1, 0)),
                     index=z.index)


def monthly_ic(signal: pd.Series, forward: pd.Series) -> tuple[float, float, pd.Series]:
    frame = pd.DataFrame({"s": signal, "f": forward}).dropna()
    months = frame.groupby(frame.index.tz_localize(None).to_period("M"))
    ics = months.apply(lambda m: m["s"].corr(m["f"], method="spearman") if len(m) > 50 else np.nan).dropna()
    return ics.mean(), ics.mean() / ics.std() * np.sqrt(len(ics)), ics


def main() -> None:
    cfg = load()
    rule = cfg.anchored_rule
    with redirect_stdout(io.StringIO()):
        _, _, bars, features = make_kalman_evaluator(cfg, include_holdout=False)
    assert bars.index[-1] < pd.Timestamp(cfg.split.holdout_start, tz="UTC"), "holdout bars loaded"
    tradable = kalman_signal(features, cfg.kalman_rule).notna()

    gap = {"wheat": anchored_gap(bars, rule), "corn": anchored_gap(swap_legs(bars), rule)}
    z = {leg: anchored_signal(g, rule, tradable) for leg, g in gap.items()}
    log = {"wheat": bars["log_w"], "corn": bars["log_c"]}
    price = {"wheat": bars["W"], "corn": bars["C"]}
    print(f"development bars {bars.index[0]:%Y-%m-%d} .. {bars.index[-1]:%Y-%m-%d}, {tradable.sum():,} tradable")
    print(f"corr(wheat gap, corn gap) {gap['wheat'].corr(gap['corn']):+.2f}   "
          f"corr(z wheat, z corn) {z['wheat'].corr(z['corn']):+.2f}")

    print("\n== 1. IC: z vs the SAME leg's forward return (monthly Spearman, t across months)")
    print("bars   " + "   ".join(f"{leg:>14}" for leg in gap))
    yearly = {}
    for h in HORIZONS:
        cells = []
        for leg in gap:
            ic, t, ics = monthly_ic(z[leg], change_ahead(log[leg], bars["segment"], h))
            cells.append(f"{ic:+.3f} (t {t:4.1f})")
            if h == 71:
                yearly[leg] = ics.groupby(ics.index.year).mean()
        print(f"{h:>4}   " + "   ".join(f"{c:>14}" for c in cells))
    print("\n71-bar IC by year:\n" + pd.DataFrame(yearly).round(3).to_string())

    print("\n== 2. Who closes the wheat gap? triggers = |z wheat| first crossing 1.0")
    beta = rolling_stats(bars, rule.beta_window_sessions * BARS_PER_SESSION)["beta"]
    side = first_crossings(z["wheat"], rule.entry_z)
    at = side != 0
    print(f"{at.sum()} triggers")
    for h in SPLIT_HORIZONS:
        d_w = change_ahead(log["wheat"], bars["segment"], h)[at] * side[at]
        d_c = -change_ahead(log["corn"], bars["segment"], h)[at] * side[at] * beta[at]
        ok = d_w.notna() & d_c.notna()
        w, c = d_w[ok].mean() * 1e4, d_c[ok].mean() * 1e4
        print(f"{h:>3} bars: spread closes {w + c:+5.1f} bp = wheat {w:+5.1f} bp + corn {c:+5.1f} bp   "
              f"corn share {c / (w + c):.0%}   (wheat gains in {(d_w[ok] > 0).mean():.0%}, corn in {(d_c[ok] > 0).mean():.0%})")

    print(f"\n== 3. Each leg outright after its OWN trigger, cents (cost {rule.cost_ticks * TICK_CENTS:.2f} c round trip)")
    for leg in gap:
        side = first_crossings(z[leg], rule.entry_z)
        at = side != 0
        row = []
        for h in SPLIT_HORIZONS:
            move = ((price[leg].groupby(bars["segment"]).shift(-h) - price[leg]) * side)[at].dropna()
            row.append(f"{h:>3} bars {move.mean():+5.2f} c (wins {(move > 0).mean():.0%} avg {move[move > 0].mean():+.2f}, "
                       f"losses avg {move[move < 0].mean():+.2f}, n {len(move)})")
        print(f"{leg:>6}:")
        for line in row:
            print("   " + line)

    # added AFTER seeing 1-3 (not fixed before the run): is the IC the other leg, or the leg reverting to itself?
    print("\n== 4. (added after the run) z without the other leg: own price vs its own recent average (beta = 0)")
    for leg, leg_bars in [("wheat", bars), ("corn", swap_legs(bars))]:
        z_pair = z[leg]
        z_own = anchored_signal(anchored_gap(leg_bars.assign(ret_c=0.0), rule), rule, tradable)
        extra = z_pair - z_own * z_pair.cov(z_own) / z_own.var()       # the part of z the other leg adds
        print(f"{leg}: corr(z, own-only z) {z_pair.corr(z_own):+.2f}")
        for h in SPLIT_HORIZONS:
            forward = change_ahead(leg_bars["log_w"], leg_bars["segment"], h)
            cells = [f"{name} {ic:+.3f} (t {t:4.1f})" for name, (ic, t, _) in
                     [("with other leg", monthly_ic(z_pair, forward)), ("own only", monthly_ic(z_own, forward)),
                      ("other leg adds", monthly_ic(extra, forward))]]
            print(f"  {h:>3} bars IC  " + "   ".join(cells))


if __name__ == "__main__":
    main()
