"""
working.py
----------
The "work the position" execution rule, one implementation for the study (work_positions.py) and the live shadow
track (engine.py). The signal stays the anchored rule; this only decides how many lots to hold inside its positions.

  model entries   taken at the model's fill (the entry bar's open) while fewer than MAX_LOTS lots are held
  trim            ctx <= TRIM_AT at a bar's close, with >= trim_from lots on -> sell down to trim_to at the next open
                  (dearest lots first)
  re-add          after a trim, ctx >= readd at a bar's close -> buy 1 lot at the next open (max MAX_LOTS); once per trim
  exit            every lot at the model's final fill (the last-exiting entry's exit price)

SHADOW = the candidate tracked live (development: Sharpe 1.71 vs 1.56 holding; see live/notes.md).
"""
import numpy as np
import pandas as pd

TRIM_AT, MAX_LOTS = 0.25, 3
SHADOW = {"trim_to": 0, "readd": 0.9, "trim_from": 2}
SHADOW_NAME = "2+ lots: trim to flat at ctx <= 0.25, re-add 1 at ctx >= 0.9"


def work(members: pd.DataFrame, open_, high, low, ctx, cost: float, trim_to: int | None, readd: float | None,
         trim_from: int = 1, close=None, pnl_by_bar=None, decide_last: bool = False) -> dict:
    """Run one position bar by bar. trim_to=None = hold (no trims, no re-adds).
    members: the model's entries (entry_bar, exit_bar, side, move_c). For a position still open, pass exit_bar = the
    last bar and move_c to the last close (a mark), and decide_last=True: action_now = what the rule says at that
    close ("trim to N" / "re-add 1" / None), lots_now = the lots held."""
    side = int(members["side"].iloc[0])
    first, last = int(members["entry_bar"].min()), int(members["exit_bar"].max())
    closer = members.loc[members["exit_bar"].idxmax()]
    exit_price = open_[int(closer["entry_bar"])] + side * closer["move_c"]   # the model's final fill
    entries = members.groupby("entry_bar").size()
    lots, realised, worst, trips, armed, pending = [], 0.0, 0.0, 0, False, None
    marked = 0.0                                   # equity at the previous bar's close (for the daily P&L)
    for bar in range(first, last + 1):
        if pending == "trim":
            keep = sorted(lots, key=lambda p: side * p)[:trim_to]          # long: keep the cheapest
            for price in sorted(lots, key=lambda p: side * p)[trim_to:]:
                realised += side * (open_[bar] - price) - cost
                trips += 1
            lots = keep
        elif pending == "add":
            lots.append(open_[bar])
        pending = None
        for _ in range(int(entries.get(bar, 0))):
            if len(lots) < MAX_LOTS:
                lots.append(open_[bar])
        mark = low[bar] if side > 0 else high[bar]
        worst = min(worst, realised + sum(side * (mark - p) for p in lots))
        if pnl_by_bar is not None and bar < last:    # mark to market at the close; the last bar takes the exit
            now = realised + sum(side * (close[bar] - p) for p in lots)
            pnl_by_bar[bar] += now - marked
            marked = now
        if (bar == last and not decide_last) or trim_to is None or np.isnan(ctx[bar]):
            continue
        if ctx[bar] <= TRIM_AT and len(lots) > trim_to and len(lots) >= trim_from:
            pending, armed = "trim", True
        elif ctx[bar] >= readd and armed and len(lots) < MAX_LOTS:
            pending, armed = "add", False
    lots_now = len(lots)
    realised += sum(side * (exit_price - p) - cost for p in lots)
    if pnl_by_bar is not None:
        pnl_by_bar[last] += realised - marked
    action = {"trim": f"trim to {trim_to}", "add": "re-add 1"}.get(pending) if decide_last else None
    return {"net_c": realised, "mae_c": worst, "trips": trips + lots_now, "lots_now": lots_now, "action_now": action}


if __name__ == "__main__":
    # 3 longs; ctx dips to 0.1 after bar 3 (trim to 0 at bar 4's open), back to 0.95 after bar 5 (re-add at bar 6)
    open_ = np.array([100.0, 99, 98, 97, 102, 101, 99, 103])
    high, low = open_ + 1, open_ - 1
    ctx = np.array([0.9, 0.9, 0.9, 0.1, 0.5, 0.95, 0.9, 0.9])
    members = pd.DataFrame({"entry_bar": [0, 1, 2], "exit_bar": [7, 7, 7], "side": 1, "move_c": [3.0, 4.0, 5.0]})
    held = work(members, open_, high, low, ctx, 0.0, None, None)
    assert held["net_c"] == 12.0 and held["lots_now"] == 3                 # 3 lots, all exit at 103
    worked = work(members, open_, high, low, ctx, 0.0, **SHADOW)
    # sell 100, 99, 98 at bar 4's open 102 (+2 +3 +4), buy 1 at bar 6's open 99, exit at 103 (+4)
    assert worked["net_c"] == 13.0 and worked["trips"] == 4, worked
    single = work(members.iloc[[0]], open_, high, low, ctx, 0.0, **SHADOW)
    assert single["trips"] == 1                                            # a single lot is never trimmed
    now = work(members.assign(exit_bar=3), open_, high, low, ctx, 0.0, **SHADOW, decide_last=True)
    assert now["action_now"] == "trim to 0" and now["lots_now"] == 3
    print("working.py self-check OK")
