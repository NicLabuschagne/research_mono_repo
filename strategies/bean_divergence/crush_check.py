"""
crush_check.py
--------------
ONE-TIME check of the crush-led lead on data no bean study has used: the NinjaTrader 1-minute history (Tradovate,
data/raw/ninja/beans_1min.csv), signals from CHECK_START to CHECK_END. After 2026-12-08 the data is in the ledger
(backfill from 2026-12-09, live from 2026-12-15), so it stops there. Run once; the result is logged either way.

    python -m strategies.bean_divergence.crush_check

Fixed BEFORE the run (trader + Claude, 2026-12-15):
  signals   the ledger's rule and fills on the NinjaTrader 15-min bars (entry max(9, 0.5 ATR), stop max(14, 1.0 ATR),
            target max(9, 1.0 ATR), no time stop, 1 tick cost, stops 1 tick worse); wrong end (Day % <= 20) left out.
  groups    CRUSH = gap_driver(..., 60 min) == "Crush" (share definition); REST = every other non-wrong-end signal.
  window    signals 2026-09-01 .. 2026-12-08 (the first two weeks of the file warm up the Kalman, ATR and percentiles).
  PASS      CRUSH earns > 0 net per trade AND more than REST. Expected size (development): CRUSH +2.37 t, REST +0.51.
Known in advance: ~1.7 crush-led trades a week -> roughly 15-25 trades; a pass cannot prove the lead, a clear fail
(CRUSH well below REST) would argue against acting on it.
"""
import numpy as np
import pandas as pd

from strategies.bean_divergence.fair_value import load
from strategies.bean_divergence.ledger import exit_of, signal_table
from strategies.bean_divergence.triggers import NINJA_FILE, TICK_USD, gap_events
from strategies.crush_strategy.data_ingest import build_bars

CHECK_START, CHECK_END = pd.Timestamp("2026-09-01", tz="UTC"), pd.Timestamp("2026-12-09", tz="UTC")

if __name__ == "__main__":
    r = load().research
    bars = build_bars(NINJA_FILE, r.bar_minutes)
    card = signal_table(bars)
    o, h, l = (bars[f"ZS_adj_{k}"].values for k in ("open", "high", "low"))
    sid, times = bars["session_id"].values, bars.index
    rows = []
    for b, side in gap_events(card["gap"].values, card["entry_level"].values, sid, r.rearm_share):
        if not (CHECK_START <= times[b] < CHECK_END) or np.isnan(card["atr"].iloc[b]):
            continue
        if b + 1 >= len(bars) or sid[b + 1] != sid[b]:
            continue
        position = card["day_position"].iloc[b]
        if (position if side > 0 else 1 - position) <= 0.2:
            continue                                                # wrong end: out, as fixed above
        done = exit_of(o, h, l, b + 1, len(bars), side, card["stop_ticks"].iloc[b], card["target_ticks"].iloc[b], r.cost_ticks)
        if done is None:
            continue
        driver = card["driver_short" if side > 0 else "driver_long"].iloc[b]
        rows.append({"signal": times[b], "side": "short" if side > 0 else "long", "group": "CRUSH" if driver == "Crush" else "REST",
                     "exit": done[2], "net": done[3]})
    t = pd.DataFrame(rows)
    print(f"signals {CHECK_START:%Y-%m-%d} .. {CHECK_END - pd.Timedelta(days=1):%Y-%m-%d}, NinjaTrader data, wrong end out: {len(t)} trades\n")
    summary = t.groupby("group")["net"].agg(trades="count", net_per_trade="mean", win=lambda n: (n > 0).mean(),
                                              total="sum", sd="std")
    summary["total $"] = summary["total"] * TICK_USD
    print(summary.round(2).to_string(), "\n")
    crush, rest = t.loc[t["group"] == "CRUSH", "net"], t.loc[t["group"] == "REST", "net"]
    ok = crush.mean() > 0 and crush.mean() > rest.mean()
    se = np.sqrt(crush.var() / len(crush) + rest.var() / len(rest))
    print(f"CRUSH - REST: {crush.mean() - rest.mean():+.2f} t per trade (standard error {se:.1f} t)")
    print(f"VERDICT: {'PASS' if ok else 'FAIL'}\n")
    print(t[t["group"] == "CRUSH"].to_string(index=False))
