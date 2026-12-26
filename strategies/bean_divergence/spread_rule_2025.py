"""
spread_rule_2025.py
-------------------
ONE run of the spread rule found on development (fast_reverters.py + the overlap check) on 2024-12-01 .. 2025-12-16,
data never used to design any SPREAD rule (spread_diagnostic only looked at 2025's gross fixed-horizon P&L of the
outright signals). Logged whatever it shows.

    python -m strategies.bean_divergence.spread_rule_2025

Fixed BEFORE the run (trader + Claude, 2026-12-15), cut-offs from development only (Jan 2021 - Nov 2024):
  signal    slow gap (Kalman drift x 1/100) >= 1.5 x its spread ATR, re-arm at half, new session resets.
  filter    LIVE: the live-Kalman gap in the signal's direction >= the development 75th percentile (in its spread ATRs)
            AND BUSY: the slow gap's spread ATR >= the development 75th percentile (absolute ticks, as found).
  trade     spread, hedge (slow Kalman) frozen at the signal, every leg at the next open; exit at the first close where
            the slow gap reaches fair value, or after 4 h; no stop; cost 2.32 ZS ticks.
  development (in-sample, the cell was found by looking): 154 trades, +5.41 t, 2021-22 +3.46, 2023-Nov24 +9.86.
  VERDICT   POSITIVE if net per trade > 0 at full cost; t-stat, trade count, hit rate reported alongside. Known in
            advance: ~0.75 trades a week -> about 40 trades (fewer if the spread is quiet in 2025 - the BUSY cut-off is
            absolute); a positive result cannot prove the edge, a clearly negative one argues against it.
  Reported, not judged: LIVE alone, BUSY alone, all signals.
"""
import numpy as np
import pandas as pd

from core_quant.config import ROOT
from strategies.bean_divergence.fair_value import load
from strategies.bean_divergence.fast_reverters import signal_rows
from strategies.bean_divergence.triggers import TICK_USD
from strategies.crush_strategy.data_ingest import build_bars


def summary(x: pd.Series, weeks: float) -> dict:
    return {"trades": len(x), "per week": len(x) / weeks, "net/trade (t)": x.mean(),
            "t-stat": x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 1 else np.nan, "hit": (x > 0).mean(),
            "avg win": x[x > 0].mean(), "avg loss": x[x <= 0].mean(), "total $": x.sum() * TICK_USD}


if __name__ == "__main__":
    cfg = load()
    bars = build_bars(ROOT / cfg.data_path, cfg.research.bar_minutes)
    td = bars["trading_date"]
    dev = ((td >= pd.Timestamp(cfg.split.development_start)) & (td < pd.Timestamp(cfg.split.holdout_start))).values
    late = (td >= pd.Timestamp(cfg.split.holdout_start)).values
    d = signal_rows(bars, dev)
    live_cut, busy_cut = d["live gap"].quantile(0.75), d["vol"].quantile(0.75)
    t = signal_rows(bars, late)
    t["LIVE"], t["BUSY"] = t["live gap"] >= live_cut, t["vol"] >= busy_cut
    weeks = len(pd.bdate_range(bars.index[late][0].date(), bars.index[late][-1].date())) / 5

    print(f"cut-offs from development: live gap >= {live_cut:.3f} spread ATRs, spread ATR >= {busy_cut:.3f} t")
    print(f"2025 spread ATR median {t['vol'].median():.2f} t (development {d['vol'].median():.2f}); "
          f"BUSY share {t['BUSY'].mean():.0%}, LIVE share {t['LIVE'].mean():.0%} (development 25% each)\n")
    rule = t["LIVE"] & t["BUSY"]
    table = pd.DataFrame({"RULE: LIVE and BUSY": summary(t.loc[rule, "net"], weeks),
                          "LIVE alone": summary(t.loc[t["LIVE"], "net"], weeks),
                          "BUSY alone": summary(t.loc[t["BUSY"], "net"], weeks),
                          "all signals": summary(t["net"], weeks)}).T
    print(table.round(2).to_string(), "\n")
    print("by quarter (rule trades):")
    q = pd.PeriodIndex(bars.index[t.loc[rule, "bar"]].tz_convert(None), freq="Q").astype(str)
    print(t.loc[rule].groupby(q)["net"].agg(trades="count", net_per_trade="mean", total="sum").round(2).to_string())
    n = t.loc[rule, "net"]
    verdict = "NOT TESTABLE (no trades)" if n.empty else ("POSITIVE" if n.mean() > 0 else "NEGATIVE")
    print(f"\nVERDICT (rule net per trade > 0): {verdict} ({n.mean():+.2f} t vs +5.41 in development)")
