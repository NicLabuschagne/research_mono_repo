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
Optional, off by default (stop_study.py tests them; the live shadow does not use them yet):
  safety stop     one stop on the whole position at average entry price -/+ stop_k x sigma (cents); a stop order:
                  fills at the level, or at the bar's open if it opens through it, then 1 tick worse. Once hit the
                  position is flat and takes no more entries or re-adds.
  position cap    stop_total (cents): one stop where the position's total P&L (trims realised + lots open) reaches
                  -stop_total, whatever the number of lots; same fill rule, then no more lots.
  blocked bars    no new lots (model entries, re-adds) fill on these bars (e.g. around a USDA report)
  cut bars        at these bars' open, sell down to 1 lot (dearest first)

SHADOW = the candidate tracked live (development: Sharpe 1.71 vs 1.56 holding; see live/notes.md).
"""
import numpy as np
import pandas as pd

TRIM_AT, MAX_LOTS = 0.25, 3
SHADOW = {"trim_to": 0, "readd": 0.9, "trim_from": 2}
SHADOW_NAME = "2+ lots: trim to flat at ctx <= 0.25, re-add 1 at ctx >= 0.9"


def work(members: pd.DataFrame, open_, high, low, ctx, cost: float, trim_to: int | None, readd: float | None,
         trim_from: int = 1, close=None, pnl_by_bar=None, decide_last: bool = False, stop_k: float | None = None,
         sigma: float = 0.0, stop_total: float | None = None, blocked=frozenset(), cut_bars=frozenset(), slip: float = 0.25) -> dict:
    """Run one position bar by bar. trim_to=None = hold (no trims, no re-adds).
    members: the model's entries (entry_bar, exit_bar, side, move_c). For a position still open, pass exit_bar = the
    last bar and move_c to the last close (a mark), and decide_last=True: action_now = what the rule says at that
    close ("trim to N" / "re-add 1" / None), lots_now = the lots held."""
    side = int(members["side"].iloc[0])
    first, last = int(members["entry_bar"].min()), int(members["exit_bar"].max())
    closer = members.loc[members["exit_bar"].idxmax()]
    exit_price = open_[int(closer["entry_bar"])] + side * closer["move_c"]   # the model's final fill
    entries = members.groupby("entry_bar").size()
    lots, realised, worst, trips, armed, pending, stopped = [], 0.0, 0.0, 0, False, None, False
    marked = 0.0                                   # equity at the previous bar's close (for the daily P&L)

    def sell_down_to(keep_n: int, price: float) -> None:
        nonlocal lots, realised, trips
        ordered = sorted(lots, key=lambda p: side * p)                     # long: cheapest first, kept
        for p in ordered[keep_n:]:
            realised += side * (price - p) - cost
            trips += 1
        lots = ordered[:keep_n]

    for bar in range(first, last + 1):
        if pending == "trim":
            sell_down_to(trim_to, open_[bar])
        elif pending == "add":
            if bar in blocked:
                armed = True                       # the re-add waits for an open bar
            else:
                lots.append(open_[bar])
        pending = None
        if bar in cut_bars and len(lots) > 1:
            sell_down_to(1, open_[bar])
        if not stopped and bar not in blocked:
            for _ in range(int(entries.get(bar, 0))):
                if len(lots) < MAX_LOTS:
                    lots.append(open_[bar])
        levels = []
        if stop_k is not None and lots:
            levels.append(sum(lots) / len(lots) - side * stop_k * sigma)
        if stop_total is not None and lots:                # price where realised + open P&L = -stop_total
            levels.append(sum(lots) / len(lots) - side * (stop_total + realised) / len(lots))
        if levels:
            level = max(levels) if side > 0 else min(levels)                # the nearer stop
            if (low[bar] <= level) if side > 0 else (high[bar] >= level):
                through = (open_[bar] <= level) if side > 0 else (open_[bar] >= level)
                sell_down_to(0, (open_[bar] if through else level) - side * slip)
                stopped = True
        if stop_total is not None and not lots and realised <= -stop_total:
            stopped = True                                 # lost the cap on trims alone: take no more lots
        mark = low[bar] if side > 0 else high[bar]
        worst = min(worst, realised + sum(side * (mark - p) for p in lots))
        if pnl_by_bar is not None and bar < last:    # mark to market at the close; the last bar takes the exit
            now = realised + sum(side * (close[bar] - p) for p in lots)
            pnl_by_bar[bar] += now - marked
            marked = now
        if (bar == last and not decide_last) or trim_to is None or stopped or np.isnan(ctx[bar]):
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
    return {"net_c": realised, "mae_c": worst, "trips": trips + lots_now, "lots_now": lots_now, "action_now": action,
            "stopped": stopped}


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
    # safety stop: one long at 100, sigma 2, k 1.5 -> stop at 97. Bar 2 trades down to 96.5: fill 97, 1 tick worse
    one = members.iloc[[0]].assign(exit_bar=3)
    o, h = np.array([100.0, 99, 98, 99]), np.array([101.0, 100, 99, 100])
    stop = work(one, o, h, np.array([99.0, 98.5, 96.5, 98]), ctx, 0.0, None, None, stop_k=1.5, sigma=2.0)
    assert stop["stopped"] and stop["net_c"] == -3.25 and stop["lots_now"] == 0, stop
    gapped = work(one, np.array([100.0, 99, 95, 99]), h, np.array([99.0, 98.5, 94, 98]), ctx, 0.0, None, None,
                  stop_k=1.5, sigma=2.0)
    assert gapped["net_c"] == -5.25, gapped                               # opened through the stop: fill 95, 1 tick worse
    # position cap 6 c on 3 longs (100, 99, 98: open at bar 2 = -3 c at 98); bar 3 low 96: total -6 c at 97.0
    capped = work(members.assign(exit_bar=3), open_, high, np.array([99.0, 98, 97, 96, 0, 0, 0, 0]), ctx, 0.0, None, None,
                  stop_total=6.0)
    assert capped["stopped"] and capped["net_c"] == -6.0 - 3 * 0.25, capped     # 3 lots, each 1 tick worse
    # bar 1 blocked: its entry (99) is skipped; cut at bar 3's open (97): sell 100, keep 98, exit 103
    cut = work(members, open_, high, low, ctx, 0.0, None, None, blocked={1}, cut_bars={3})
    assert cut["net_c"] == (97 - 100) + (103 - 98), cut
    print("working.py self-check OK")
