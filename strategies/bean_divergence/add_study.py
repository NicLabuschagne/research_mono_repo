"""
add_study.py
------------
Should the bean BASELINE add one more contract when the dislocation goes deeper? Development only (Jan 2021 - Nov
2024), the baseline's signals and fills (ledger.exit_of), every trade with its OWN ATR stop / target, no time stop.

    python -m strategies.bean_divergence.add_study

Fixed BEFORE the run (trader + Claude, 2026-12-15), one setting, no grid:
  FIRST   one trade per side at a time: a signal while a same-side trade is open is ignored.
  ADD     FIRST, plus at most ONE add per first trade: at a 15-min close while the first trade is open, if the gap in the
          trade's direction is >= the first signal's |gap| + 0.5 x its ATR (one entry unit deeper), buy / sell one more
          at the next open (same session). The add gets its own stop max(14, 1.0 ATR) / target max(9, 1.0 ATR) from the
          ATR at its own signal bar. Its fill is the better average price the trader wants.
  (LEDGER = the ledger's rule as it is: every re-armed signal is a new contract, shown for reference only.)
PASS: the ADD trades on their own earn > 0 net per trade in BOTH halves (2021-22, 2023-Nov24) AND t >= 2.0.
Also reported, not part of the pass: how often first + add are both stopped (a doubled loss), the worst combined
position, and position net per trade vs FIRST alone.
"""
import numpy as np
import pandas as pd

from strategies.bean_divergence.fair_value import half_label, load
from strategies.bean_divergence.ledger import exit_of, signal_table
from strategies.bean_divergence.triggers import build, gap_events

ADD_ATR = 0.5


def find_add(gap, sid, side: int, signal_bar: int, first_gap: float, atr: float, first_exit: int):
    """First close t (first entry bar .. the bar before the first trade's exit) where side x gap >= |first gap| +
    ADD_ATR x atr and the next bar is in the same session; None if there is none."""
    deeper = abs(first_gap) + ADD_ATR * atr
    for t in range(signal_bar + 1, first_exit):
        if side * gap[t] >= deeper and t + 1 < len(gap) and sid[t + 1] == sid[t]:
            return t
    return None


if __name__ == "__main__":
    # self-check: short signal at bar 0 (gap 10, ATR 8 -> add at 14); gap 13 at bar 1 (no), 15 at bar 2 (add); first exits bar 4
    assert find_add(np.array([10.0, 13, 15, 16, 2]), np.ones(5), 1, 0, 10.0, 8.0, 4) == 2
    assert find_add(np.array([10.0, 13, 15, 16, 2]), np.ones(5), 1, 0, 10.0, 8.0, 2) is None   # first already closed
    cfg = load()
    r = cfg.research
    bars, _, _, _, _ = build(cfg, live=True)
    card = signal_table(bars)
    o, h, l = (bars[f"ZS_adj_{k}"].values for k in ("open", "high", "low"))
    gap, sid, atr = card["gap"].values, bars["session_id"].values, card["atr"].values
    stop_t, target_t = card["stop_ticks"].values, card["target_ticks"].values
    dev = (bars["trading_date"] >= pd.Timestamp(cfg.split.development_start)).values
    half = half_label(bars["trading_date"])

    def trade(b, side):
        return exit_of(o, h, l, b + 1, len(bars), side, stop_t[b], target_t[b], r.cost_ticks)

    ledger, firsts, adds = [], [], []
    busy_until = {1: -1, -1: -1}                                    # per side: bar the open FIRST trade exits on
    for b, side in gap_events(gap, card["entry_level"].values, sid, r.rearm_share):
        if not dev[b] or np.isnan(atr[b]) or b + 1 >= len(bars) or sid[b + 1] != sid[b]:
            continue
        done = trade(b, side)
        if done is None:
            continue                                                # still open at the end of the data
        ledger.append(done[3])
        if b + 1 <= busy_until[side]:
            continue                                                # FIRST: a same-side trade is still open
        busy_until[side] = done[0]
        row = {"bar": b, "half": half[b], "net": done[3], "how": done[2], "add_net": np.nan, "add_how": ""}
        a = find_add(gap, sid, side, b, gap[b], atr[b], done[0])
        if a is not None and not np.isnan(atr[a]):
            add = trade(a, side)
            if add is not None:
                row.update(add_net=add[3], add_how=add[2], add_bars_after=a - b)
                adds.append(add[3])
        firsts.append(row)
    t = pd.DataFrame(firsts)
    with_add = t.dropna(subset=["add_net"])
    weeks = bars.loc[dev, "trading_date"].nunique() / 5

    print(f"development: LEDGER rule {len(ledger)} trades, {np.mean(ledger):+.2f} t each, total {np.sum(ledger):+.0f} t (reference)")
    print(f"FIRST: {len(t)} trades ({len(t) / weeks:.1f} a week), {t['net'].mean():+.2f} t each, win {(t['net'] > 0).mean():.0%}, "
          f"total {t['net'].sum():+.0f} t")
    print(f"ADD fired on {len(with_add)} of them ({len(with_add) / len(t):.0%}), median {with_add['add_bars_after'].median() / 4:.1f} h after "
          f"the signal\n")

    add = with_add["add_net"]
    tstat = add.mean() / add.std() * np.sqrt(len(add))
    halves = with_add.groupby("half")["add_net"].mean()
    print(f"ADD trades alone: {add.mean():+.2f} t each (t {tstat:.2f}), win {(add > 0).mean():.0%}, avg win {add[add > 0].mean():+.1f} / "
          f"loss {add[add < 0].mean():+.1f}; by half {halves.round(2).to_dict()}")
    ok = (halves > 0).all() and tstat >= 2.0
    print(f"VERDICT: {'PASS' if ok else 'FAIL'}\n")

    print(f"the FIRST trades that got an add: {with_add['net'].mean():+.2f} t each (FIRST trades without one: "
          f"{t.loc[t['add_net'].isna(), 'net'].mean():+.2f} t)")
    both_stopped = ((with_add["how"] == "stop") & (with_add["add_how"] == "stop")).mean()
    position = with_add["net"] + with_add["add_net"]
    print(f"first + add as a position: {position.mean():+.2f} t per position, both stopped {both_stopped:.0%}, "
          f"worst {position.min():+.0f} t (worst single FIRST trade {t['net'].min():+.0f} t)")
    print(f"FIRST + ADD book: {t['net'].sum() + add.sum():+.0f} t on {len(t) + len(add)} contracts "
          f"({(t['net'].sum() + add.sum()) / (len(t) + len(add)):+.2f} t each) vs FIRST {t['net'].sum():+.0f} t on {len(t)}")
