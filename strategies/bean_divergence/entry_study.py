"""
entry_study.py
--------------
Market vs limit entries for the bean BASELINE, replayed on the 1-MINUTE research data (a limit fill, the stop and the
target need the order of prices inside a 15-min bar). Development only (Jan 2021 - Nov 2024). Same signals (15-min
closes, ledger rule), same ATR stop / target in ticks FROM THE FILL, no time stop, 1 tick round-trip cost, stops 1 tick
worse; stop before target inside one minute.

    python -m strategies.bean_divergence.entry_study

Fixed BEFORE the run (trader + Claude, 2026-12-15):
  MARKET        buy / sell at the first minute's open after the signal bar closes (the ledger's entry).
  LIMIT@OPEN    a limit at that open price, resting for the 15 minutes of the entry bar, then cancelled (no trade).
                Filled only if price trades 1 tick THROUGH it (a touch is not a fill: queue).
  LIMIT+1       a limit 1 tick better than that open, same 15 minutes. Two fill models as bounds:
                touch (price reaches it) and through (price trades 1 tick beyond it).
A missed limit = no trade = 0. Compared per SIGNAL, paired with MARKET.
PASS (per variant): the mean per-signal difference vs MARKET is > 0 in BOTH halves (2021-22, 2023-Nov24) and t >= 2.0.
Also reported: fill rate, net per FILLED trade, and what MARKET made on the signals the limit missed (adverse selection:
a limit tends to miss the trades that run straight away).
"""
import numpy as np
import pandas as pd

from core_quant.config import ROOT
from strategies.bean_divergence.fair_value import TICK_CENTS, half_label, load
from strategies.bean_divergence.ledger import STOP_SLIP_TICKS, signal_table
from strategies.bean_divergence.triggers import build, gap_events
from strategies.crush_strategy.data_ingest import (add_sessions, add_switch_free_returns, back_adjust,
                                                   flag_contract_switches, load_minute_data)

LOOK_MINUTES = 200_000                       # how far ahead a trade is followed (about 6 months of minutes)


def minute_bars(path) -> pd.DataFrame:
    """1-minute back-adjusted prices, adjusted exactly as the 15-min bars are (same pipeline, before resampling):
    every leg's adjusted open / high / low / close, its raw close (contract notional), session_id."""
    data = back_adjust(flag_contract_switches(add_switch_free_returns(add_sessions(load_minute_data(path)))))
    cols = [f"{leg}_adj_{k}" for leg in ("ZS", "ZM", "ZL") for k in ("open", "high", "low", "close")]
    return data[cols + ["ZS_close", "ZM_close", "ZL_close", "session_id"]]


def run_from(o, h, l, f: int, entry: float, side: int, stop_t: float, target_t: float, cost: float,
             target_from_next: bool) -> float | None:
    """Net ticks of a trade filled at `entry` in minute f (side +1 = SHORT). The stop is checked from minute f, the
    target from f (market fill at f's open) or from f + 1 (a limit filled somewhere inside f). None = never closed."""
    stop, target = entry + side * stop_t * TICK_CENTS, entry - side * target_t * TICK_CENTS
    end = min(f + LOOK_MINUTES, len(o))
    hit_stop = (h[f:end] >= stop) if side > 0 else (l[f:end] <= stop)
    hit_target = (l[f:end] <= target) if side > 0 else (h[f:end] >= target)
    if target_from_next:
        hit_target[0] = False
    s = np.argmax(hit_stop) if hit_stop.any() else None
    t = np.argmax(hit_target) if hit_target.any() else None
    if s is None and t is None:
        return None
    if t is None or (s is not None and s <= t):                    # stop first, also inside the same minute
        fill = max(o[f + s], stop) if side > 0 else min(o[f + s], stop)
        if s == 0:
            fill = stop                                            # filled inside f: the open was before our entry
        return -side * (fill - entry) / TICK_CENTS - cost - STOP_SLIP_TICKS
    fill = min(o[f + t], target) if side > 0 else max(o[f + t], target)
    if t == 0:
        fill = target
    return -side * (fill - entry) / TICK_CENTS - cost


def limit_fill(o, h, l, m0: int, m1: int, price: float, side: int, through: int) -> int | None:
    """First minute in m0..m1-1 where a limit at `price` fills: price trades `through` ticks beyond it (a SHORT sells,
    so it needs price ABOVE: side +1 = short)."""
    level = price + side * through * TICK_CENTS
    hit = (h[m0:m1] >= level) if side > 0 else (l[m0:m1] <= level)
    return m0 + int(np.argmax(hit)) if hit.any() else None


if __name__ == "__main__":
    # self-check: a long (side -1) at 100, stop 4 t (99), target 4 t (101); minute 2 reaches 101 -> +4 - 1 cost
    o, h, l = np.array([100.0, 100.2, 100.5]), np.array([100.3, 100.6, 101.1]), np.array([99.9, 100.0, 100.4])
    assert run_from(o, h, l, 0, 100.0, -1, 4, 4, 1.0, False) == 3.0
    assert limit_fill(o, h, l, 0, 3, 99.75, -1, 1) is None and limit_fill(o, h, l, 0, 3, 100.0, -1, 0) == 0
    cfg = load()
    r = cfg.research
    bars, _, _, _, _ = build(cfg, live=True)
    card = signal_table(bars)
    minutes = minute_bars(ROOT / cfg.data_path)
    mo, mh, ml = (minutes[f"ZS_adj_{k}"].values for k in ("open", "high", "low"))
    gap, sid, atr = card["gap"].values, bars["session_id"].values, card["atr"].values
    dev = (bars["trading_date"] >= pd.Timestamp(cfg.split.development_start)).values
    half = half_label(bars["trading_date"])
    # 15-min bars are labelled by their LAST minute; the minutes of bar b+1 are (label b, label b+1]
    first_after = minutes.index.searchsorted(bars.index, side="right")

    rows = []
    for b, side in gap_events(gap, card["entry_level"].values, sid, r.rearm_share):
        if not dev[b] or np.isnan(atr[b]) or b + 1 >= len(bars) or sid[b + 1] != sid[b]:
            continue
        m0, m1 = first_after[b], first_after[b + 1]               # the entry bar's minutes
        stop_t, target_t, open_ = card["stop_ticks"].iloc[b], card["target_ticks"].iloc[b], mo[m0]
        row = {"half": half[b], "MARKET": run_from(mo, mh, ml, m0, open_, side, stop_t, target_t, r.cost_ticks, False)}
        better = open_ + side * TICK_CENTS                       # 1 tick better: a short sells higher
        for name, price, through in [("LIMIT@OPEN", open_, 1), ("LIMIT+1 touch", better, 0), ("LIMIT+1 through", better, 1)]:
            f = limit_fill(mo, mh, ml, m0, m1, price, side, through)
            row[name] = 0.0 if f is None else run_from(mo, mh, ml, f, price, side, stop_t, target_t, r.cost_ticks, True)
            row[f"{name} filled"] = f is not None
        rows.append(row)
    t = pd.DataFrame(rows).dropna()                              # drop trades still open at the end of the data
    print(f"development signals: {len(t)}; MARKET on 1-minute data: {t['MARKET'].mean():+.2f} t per trade "
          f"(15-min replay of the same rule: +0.65), win {(t['MARKET'] > 0).mean():.0%}\n")
    for name in ["LIMIT@OPEN", "LIMIT+1 touch", "LIMIT+1 through"]:
        filled = t[f"{name} filled"]
        d = t[name] - t["MARKET"]
        halves = {k: round(part[name].mean() - part["MARKET"].mean(), 2) for k, part in t.groupby("half")}
        tstat = d.mean() / d.std() * np.sqrt(len(d))
        ok = all(v > 0 for v in halves.values()) and tstat >= 2.0
        print(f"{name}: fills {filled.mean():.0%} of signals; net per FILLED trade {t.loc[filled, name].mean():+.2f} t "
              f"(MARKET on the same trades {t.loc[filled, 'MARKET'].mean():+.2f}); MARKET on the MISSED ones "
              f"{t.loc[~filled, 'MARKET'].mean():+.2f} t")
        print(f"   per signal {t[name].mean():+.2f} t vs MARKET {t['MARKET'].mean():+.2f}: difference {d.mean():+.2f} "
              f"(t {tstat:.2f}), by half {halves} -> {'PASS' if ok else 'FAIL'}\n")
