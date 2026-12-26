"""
loss_themes.py
--------------
DESCRIPTIVE (no verdict, nothing changes): what do the bean BASELINE's winners and losers look like at the signal?
Development only (Jan 2021 - Nov 2024), the ledger's rule and fills. Every feature uses the signal bar and before.

    python -m strategies.bean_divergence.loss_themes

Features (trader's questions, 2026-12-15):
  extremity   where the signal close sits in the CBOT trading day's range so far, in the trade's direction:
              1 = at the day's high for a short (low for a long), 0 = at the other end
  fresh       the signal bar itself made the day's new high (short) / new low (long)
  range_atr   the day's range so far / the next-hour ATR: how much the day has already moved
  push_atr    the last hour's price move INTO the signal (in the direction that made the gap) / ATR
  session     asia / europe / us at the signal
Many cuts are looked at here: anything that seems to matter is a lead to pre-register and check on data not used,
not a rule.
"""
import numpy as np
import pandas as pd

from strategies.bean_divergence.fair_value import TICK_CENTS, half_label, load, session_label
from strategies.bean_divergence.ledger import exit_of, signal_table
from strategies.bean_divergence.triggers import build, gap_events


def day_so_far(bars: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Highest high and lowest low of the trading day up to and including each bar."""
    day = bars["trading_date"]
    return (bars["ZS_adj_high"].groupby(day).cummax().values, bars["ZS_adj_low"].groupby(day).cummin().values)


def table(t: pd.DataFrame, by: str) -> pd.DataFrame:
    """Net per trade, win rate, average winner / loser per group, and net per trade in each half."""
    rows = {}
    for key, g in t.groupby(by, observed=True):
        rows[key] = {"trades": len(g), "net/trade": g["net"].mean(), "win": (g["net"] > 0).mean(),
                     "avg win": g.loc[g["net"] > 0, "net"].mean(), "avg loss": g.loc[g["net"] < 0, "net"].mean(),
                     **{f"net {h}": part["net"].mean() for h, part in g.groupby("half")}}
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    # self-check: the day's running high / low restart on a new trading date
    toy = pd.DataFrame({"trading_date": ["d1", "d1", "d2"], "ZS_adj_high": [5.0, 4.0, 3.0], "ZS_adj_low": [1.0, 2.0, 2.5]})
    hi, lo = day_so_far(toy)
    assert list(hi) == [5, 5, 3] and list(lo) == [1, 1, 2.5]

    pd.set_option("display.width", 200)
    cfg = load()
    r = cfg.research
    bars, _, _, _, _ = build(cfg, live=True)
    card = signal_table(bars)
    o, h, l, c = (bars[f"ZS_adj_{k}"].values for k in ("open", "high", "low", "close"))
    gap, sid, atr = card["gap"].values, bars["session_id"].values, card["atr"].values
    dev = (bars["trading_date"] >= pd.Timestamp(cfg.split.development_start)).values
    half, session = half_label(bars["trading_date"]), session_label(bars.index, bars["session_type"])
    hi, lo = day_so_far(bars)

    rows = []
    for b, side in gap_events(gap, card["entry_level"].values, sid, r.rearm_share):
        if not dev[b] or np.isnan(atr[b]) or b + 1 >= len(bars) or sid[b + 1] != sid[b] or b < 4:
            continue
        done = exit_of(o, h, l, b + 1, len(bars), side, card["stop_ticks"].iloc[b], card["target_ticks"].iloc[b], r.cost_ticks)
        if done is None:
            continue
        position = (c[b] - lo[b]) / (hi[b] - lo[b]) if hi[b] > lo[b] else 0.5
        rows.append({"half": half[b], "session": session[b], "net": done[3], "how": done[2],
                     "extremity": position if side > 0 else 1 - position,       # short: at the high = 1
                     "fresh": bool(h[b] >= hi[b]) if side > 0 else bool(l[b] <= lo[b]),
                     "range_atr": (hi[b] - lo[b]) / TICK_CENTS / atr[b],
                     "push_atr": side * (c[b] - c[b - 4]) / TICK_CENTS / atr[b],   # + = price ran in the gap's direction
                     "gap_need": abs(gap[b]) / card["entry_level"].iloc[b], "side": "short" if side > 0 else "long"})
    t = pd.DataFrame(rows)
    print(f"{len(t)} development trades, net {t['net'].mean():+.2f} t each, win {(t['net'] > 0).mean():.0%}\n")

    features = ["extremity", "range_atr", "push_atr", "gap_need"]
    print("medians, winners vs losers:")
    print(pd.DataFrame({"winners": t.loc[t["net"] > 0, features].median(), "losers": t.loc[t["net"] < 0, features].median()})
          .round(2).T.to_string(), "\n")
    print("share fresh extreme: winners", round(t.loc[t["net"] > 0, "fresh"].mean(), 2), "losers", round(t.loc[t["net"] < 0, "fresh"].mean(), 2), "\n")

    t["extremity bucket"] = pd.cut(t["extremity"], [-0.01, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0],
                                   labels=["0-20%", "20-40%", "40-60% (middle)", "60-80%", "80-95%", "95-100% (at extreme)"])
    t["range bucket"] = pd.qcut(t["range_atr"], 4, labels=["Q1 quiet day so far", "Q2", "Q3", "Q4 big day so far"])
    t["push bucket"] = pd.qcut(t["push_atr"], 4, labels=["Q1 little push", "Q2", "Q3", "Q4 strong push into signal"])
    for by in ["extremity bucket", "fresh", "range bucket", "push bucket", "session", "side"]:
        print(f"--- by {by}")
        print(table(t, by).round(2).to_string(), "\n")
    print("--- extremity bucket x session (net/trade, trades)")
    print(t.pivot_table(index="extremity bucket", columns="session", values="net", aggfunc=["mean", "count"], observed=True)
          .round(2).to_string())
