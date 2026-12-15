"""
baseline_2025.py
----------------
ONE run of the bean BASELINE (the ledger's rule, unchanged) on 2024-12-01 .. 2025-12-16, the research file's last
year. That year was the holdout of an earlier, different bean test (volume-bar Europe spread, 2026-11-03, failed);
the baseline (fixed 2026-12-14 on Jan 2021 - Nov 2024) has never been run on it. Question (trader, 2026-12-15): did
the edge fade in 2024 -> 2025, or only in autumn 2026 (crush_check: about -6 t per trade on NinjaTrader data)?

    python -m strategies.bean_divergence.baseline_2025

Fixed BEFORE the run: rule and fills as the ledger (15-min closes, entry max(9, 0.5 ATR), stop max(14, 1.0 ATR),
target max(9, 1.0 ATR), no time stop, 1 tick cost, stops 1 tick worse). The Kalman runs over the whole file (it only
looks back), signals counted from 2024-12-01. Reported: all signals (the verdict line: net per trade > 0, vs +0.65
in development), by quarter, and - descriptive only - the no-wrong-end and crush-led (share 60m) subsets.
"""
import numpy as np
import pandas as pd

from core_quant.config import ROOT
from strategies.bean_divergence.fair_value import TICK_CENTS, load
from strategies.bean_divergence.ledger import STOP_SLIP_TICKS, signal_table
from strategies.bean_divergence.triggers import TICK_USD, gap_events
from strategies.crush_strategy.data_ingest import build_bars

if __name__ == "__main__":
    cfg = load()
    r = cfg.research
    bars = build_bars(ROOT / cfg.data_path, r.bar_minutes)          # the whole file, holdout year included
    card = signal_table(bars)
    o, h, l, c = (bars[f"ZS_adj_{k}"].values for k in ("open", "high", "low", "close"))
    sid, atr, pos = bars["session_id"].values, card["atr"].values, card["day_position"].values
    year = (bars["trading_date"] >= pd.Timestamp(cfg.split.holdout_start)).values
    day = bars.index.tz_convert(None).normalize()
    days = pd.bdate_range(day[year][0], day[year][-1])

    trades = []
    for b, side in gap_events(card["gap"].values, card["entry_level"].values, sid, r.rearm_share):
        if not year[b] or np.isnan(atr[b]) or b + 1 >= len(bars) or sid[b + 1] != sid[b]:
            continue
        start = b + 1
        entry = prev = o[start]
        stop = entry + side * card["stop_ticks"].iloc[b] * TICK_CENTS
        target = entry - side * card["target_ticks"].iloc[b] * TICK_CENTS
        path, total = {}, 0.0
        for t in range(start, len(bars)):                            # marked to market at each close
            if (h[t] >= stop) if side > 0 else (l[t] <= stop):
                step = -side * ((max(o[t], stop) if side > 0 else min(o[t], stop)) - prev) / TICK_CENTS - r.cost_ticks - STOP_SLIP_TICKS
                path[t] = step; total += step; break
            if (l[t] <= target) if side > 0 else (h[t] >= target):
                step = -side * ((min(o[t], target) if side > 0 else max(o[t], target)) - prev) / TICK_CENTS - r.cost_ticks
                path[t] = step; total += step; break
            step = -side * (c[t] - prev) / TICK_CENTS; path[t] = step; total += step; prev = c[t]
        else:
            continue                                                 # still open at the end of the file
        driver = card["driver_short" if side > 0 else "driver_long"].iloc[b]
        trades.append({"path": path, "net": total, "quarter": f"{bars['trading_date'].iloc[b]:%Y}-Q{bars['trading_date'].iloc[b].quarter}",
                       "wrong": (pos[b] if side > 0 else 1 - pos[b]) <= 0.2, "crush": driver == "Crush"})
    t = pd.DataFrame(trades)

    def book(g):
        mtm = np.zeros(len(bars))
        for p in g["path"]:
            for k, v in p.items():
                mtm[k] += v
        usd = pd.Series(mtm * TICK_USD).groupby(day).sum().reindex(days, fill_value=0.0)
        eq, n = usd.cumsum(), g["net"]
        return {"trades": len(n), "per week": len(n) / (len(days) / 5), "net/trade (t)": n.mean(), "win": (n > 0).mean(),
                "t-stat": n.mean() / n.std() * np.sqrt(len(n)), "net $": usd.sum(), "Sharpe": usd.mean() / usd.std() * np.sqrt(252),
                "max DD $": (eq - eq.cummax()).min()}

    print(f"baseline on {days[0]:%Y-%m-%d} .. {days[-1]:%Y-%m-%d} (research file, never run on this rule), daily mark-to-market\n")
    print(pd.DataFrame({"ALL SIGNALS (verdict)": book(t), "no wrong end": book(t[~t["wrong"]]),
                        "no wrong end, crush-led": book(t[~t["wrong"] & t["crush"]]),
                        "no wrong end, rest": book(t[~t["wrong"] & ~t["crush"]])}).T.round(2).to_string(), "\n")
    print("all signals by quarter:")
    print(t.groupby("quarter")["net"].agg(trades="count", net_per_trade="mean", total="sum").round(2).to_string())
    print(f"\nVERDICT (all signals, net per trade > 0): {'POSITIVE' if t['net'].mean() > 0 else 'NEGATIVE'} "
          f"({t['net'].mean():+.2f} t vs +0.65 in development)")
