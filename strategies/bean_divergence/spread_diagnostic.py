"""
spread_diagnostic.py
--------------------
DIAGNOSTIC (no rule, no verdict on trading): is the bean gap signal dead in 2025, or only the OUTRIGHT way of trading
it? The same baseline signals, measured two ways at fixed horizons after entry:
  OUTRIGHT  beans alone: short beans when rich (the ledger's trade).
  SPREAD    beans against the crush hedge FIXED at the signal bar: short beans, long meal and oil in the Kalman
            elasticities (beta_meal, beta_oil) when rich. P&L in ZS ticks = ZS price at entry / tick x
            -side x [dlog ZS - beta_meal dlog ZM - beta_oil dlog ZL]. The hedge is frozen at entry: a moving fair value
            is not P&L, only the legs' prices are.
Entry: every leg at the next bar's open. Horizons: 1 h, 4 h, 16 h (closes). Gross of costs (a 3-leg spread costs
more to trade than beans alone: roughly 1 tick per leg each way). Periods: development (Jan 2021 - Nov 2024) and
2024-12..2025-12. The spread P&L is split into the beans leg and the meal + oil legs (who closed the gap).

    python -m strategies.bean_divergence.spread_diagnostic
"""
import numpy as np
import pandas as pd

from core_quant.config import ROOT
from strategies.bean_divergence.fair_value import TICK_CENTS, crush_hedge, load
from strategies.bean_divergence.ledger import signal_table
from strategies.bean_divergence.triggers import gap_events
from strategies.crush_strategy.data_ingest import build_bars

HORIZONS = {"1h": 4, "4h": 16, "16h": 64}

if __name__ == "__main__":
    cfg = load()
    r = cfg.research
    bars = build_bars(ROOT / cfg.data_path, r.bar_minutes)
    card = signal_table(bars)
    hedge = crush_hedge(bars, True, r.bar_minutes, r.kalman_drift_per_15_minutes)   # row b: state after bar b-1
    log_open = {leg: np.log(bars[f"{leg}_adj_open"].values) for leg in ("ZS", "ZM", "ZL")}
    log_close = {leg: np.log(bars[f"{leg}_adj_close"].values) for leg in ("ZS", "ZM", "ZL")}
    zs_open = bars["ZS_adj_open"].values
    sid = bars["session_id"].values
    dev = ((bars["trading_date"] >= pd.Timestamp(cfg.split.development_start))
           & (bars["trading_date"] < pd.Timestamp(cfg.split.holdout_start))).values
    late = (bars["trading_date"] >= pd.Timestamp(cfg.split.holdout_start)).values

    rows = []
    for b, side in gap_events(card["gap"].values, card["entry_level"].values, sid, r.rearm_share):
        if not (dev[b] or late[b]) or np.isnan(card["atr"].iloc[b]) or b + 1 >= len(bars) or sid[b + 1] != sid[b]:
            continue
        e = b + 1
        bm, bo = hedge["beta_meal"].iloc[b + 1], hedge["beta_oil"].iloc[b + 1]       # the hedge known at the signal close
        scale = zs_open[e] / TICK_CENTS                                              # log points -> ZS ticks
        row = {"period": "development" if dev[b] else "2025"}
        for name, k in HORIZONS.items():
            x = e + k - 1                                                            # close of the k-th bar held
            if x >= len(bars):
                row = None
                break
            d = {leg: log_close[leg][x] - log_open[leg][e] for leg in ("ZS", "ZM", "ZL")}
            beans_leg = -side * d["ZS"] * scale
            crush_leg = side * (bm * d["ZM"] + bo * d["ZL"]) * scale
            row[f"outright {name}"] = beans_leg
            row[f"spread {name}"] = beans_leg + crush_leg
            row[f"products leg {name}"] = crush_leg
        if row:
            rows.append(row)
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    for period, g in t.groupby("period", sort=False):
        out = {}
        for name in HORIZONS:
            for kind in ("outright", "spread", "products leg"):
                s = g[f"{kind} {name}"]
                out[f"{kind} {name}"] = {"mean (t)": s.mean(), "t-stat": s.mean() / s.std() * np.sqrt(len(s)),
                                         "hit": (s > 0).mean(), "sd (t)": s.std()}
        print(f"--- {period}: {len(g)} signals, GROSS ticks per signal (no costs, no stop / target)")
        print(pd.DataFrame(out).T.round(2).to_string(), "\n")
