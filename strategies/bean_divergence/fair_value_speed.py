"""
fair_value_speed.py
-------------------
DIAGNOSTIC (no rule, no verdict): with the live Kalman, ~90% of a gap "closing" is the fair value walking to the
price (RESEARCH_LOG 2026-12-15). Does a SLOWER fair value give a gap whose closes are real price moves? Development
only (Jan 2021 - Nov 2024).

    python -m strategies.bean_divergence.fair_value_speed

Per Kalman speed (the live drift x 1, 1/10, 1/100, 1/1000):
  gap        live hedge (state after the bar before), as the card; spread ATR = spread_atr_of(that gap).
  signals    gap >= 1.5 x spread ATR, re-arm at half (spread_native's K 1.5).
  held to fair  every signal held (no stop) until its gap first reaches fair value (crosses 0), capped at 4 weeks.
             "gap closed" = the gap at the signal; "spread P&L" = beans vs meal + oil frozen at entry, from the next
             open; "model walked" = the difference. Bucketed by how long the close took.
  horizons   gross spread P&L per signal at 1 h / 4 h / 16 h (the tradable view), cost 2.32 t to clear.
"""
import numpy as np
import pandas as pd

from core_quant.config import ROOT
from strategies.bean_divergence.fair_value import TICK_CENTS, crush_gap, crush_hedge, load
from strategies.bean_divergence.spread_backtest import FULL_COST, HOUR, spread_atr_of
from strategies.bean_divergence.triggers import gap_events
from strategies.crush_strategy.data_ingest import build_bars

SPEEDS = {"live (x1)": 1.0, "x 1/10": 0.1, "x 1/100": 0.01, "x 1/1000": 0.001}
K, CAP_BARS = 1.5, 4 * 5 * 23 * HOUR                  # about 4 weeks of trading bars
HORIZONS = {"1h": HOUR, "4h": 4 * HOUR, "16h": 16 * HOUR}
CLOSE_BUCKETS = [0, 1, 2, 4, 16, 80, np.inf]          # hours to reach fair value


if __name__ == "__main__":
    cfg = load()
    r = cfg.research
    bars = build_bars(ROOT / cfg.data_path, r.bar_minutes)
    lo = {leg: np.log(bars[f"{leg}_adj_open"].values) for leg in ("ZS", "ZM", "ZL")}
    lc = {leg: np.log(bars[f"{leg}_adj_close"].values) for leg in ("ZS", "ZM", "ZL")}
    sid = bars["session_id"].values
    dev = ((bars["trading_date"] >= pd.Timestamp(cfg.split.development_start))
           & (bars["trading_date"] < pd.Timestamp(cfg.split.holdout_start))).values
    weeks = len(pd.bdate_range(bars.index[dev][0].date(), bars.index[dev][-1].date())) / 5
    pd.set_option("display.width", 220)

    summary, by_speed = {}, {}
    for name, mult in SPEEDS.items():
        hedge = crush_hedge(bars, True, r.bar_minutes, r.kalman_drift_per_15_minutes * mult)
        gap = crush_gap(bars, hedge)
        g, satr = gap.values, spread_atr_of(gap)
        rows = []
        for b, side in gap_events(g, K * satr, sid, r.rearm_share):
            if not dev[b] or np.isnan(satr[b]) or b + 1 >= len(bars) or sid[b + 1] != sid[b]:
                continue
            e = b + 1
            end = min(e + CAP_BARS, len(bars))
            bm, bo = hedge["beta_meal"].iloc[e], hedge["beta_oil"].iloc[e]
            scale = bars["ZS_adj_open"].iloc[e] / TICK_CENTS
            pnl = -side * ((lc["ZS"][e:end] - lo["ZS"][e]) - bm * (lc["ZM"][e:end] - lo["ZM"][e])
                           - bo * (lc["ZL"][e:end] - lo["ZL"][e])) * scale
            cross = np.flatnonzero(side * g[e:end] <= 0)
            j = cross[0] if len(cross) else None
            row = {"gap closed": side * g[b], "hours": np.inf if j is None else (j + 1) / HOUR,
                   "spread P&L": np.nan if j is None else pnl[j]}
            row |= {h: pnl[k - 1] if len(pnl) >= k else np.nan for h, k in HORIZONS.items()}
            rows.append(row)
        t = pd.DataFrame(rows)
        closed = t[np.isfinite(t["hours"])]
        dg = gap[dev].dropna()
        summary[name] = {"gap sd (t)": dg.std(), "autocorr 1 day": dg.autocorr(23 * HOUR),
                         "spread ATR med": np.nanmedian(satr[dev]), "signals/wk": len(t) / weeks,
                         "gap at signal": t["gap closed"].median(), "reach fair %": len(closed) / len(t),
                         "median hours": closed["hours"].median(),
                         "gap closed": closed["gap closed"].mean(), "spread P&L": closed["spread P&L"].mean(),
                         "real share": closed["spread P&L"].mean() / closed["gap closed"].mean(),
                         **{f"{h} gross": t[h].mean() for h in HORIZONS},
                         **{f"{h} t": t[h].mean() / t[h].std() * np.sqrt(t[h].count()) for h in HORIZONS}}
        t["close bucket"] = pd.cut(t["hours"], CLOSE_BUCKETS, right=False,
                                   labels=["< 1 h", "1-2 h", "2-4 h", "4-16 h", "16-80 h", "80 h - 4 wk"])   # not reached in 4 weeks: inf, left out
        grp = t.groupby("close bucket", observed=True)
        by_speed[name] = pd.DataFrame({"signals": grp.size(), "share": grp.size() / len(t),
                                       "gap closed": grp["gap closed"].mean(), "spread P&L": grp["spread P&L"].mean(),
                                       "model walked": grp["gap closed"].mean() - grp["spread P&L"].mean(),
                                       "1h gross": grp["1h"].mean(), "16h gross": grp["16h"].mean()})

    print(f"signals: gap >= {K} x spread ATR, development; costs to clear {FULL_COST:.2f} t\n")
    print(pd.DataFrame(summary).T.round(2).to_string(), "\n")
    for name, tab in by_speed.items():
        print(f"--- {name}: by how long the gap took to reach fair value")
        print(tab.round(2).to_string(), "\n")
