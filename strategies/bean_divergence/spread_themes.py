"""
spread_themes.py
----------------
DESCRIPTIVE (no verdict, nothing changes): what do the SPREAD trades' winners and losers look like? The TB16 trades of
spread_backtest (ATR barriers + 16 h time barrier), development only, net at full cost (2.32 t). Every grouping
feature uses the signal bar and before; "who moved" is an OUTCOME (after entry), shown to explain, not to filter.

    python -m strategies.bean_divergence.spread_themes

Features:
  session      asia / europe / us at the signal
  driver       who opened the gap over the last hour (share definition, as the card): Crush / Beans / -
  day end      Day % in the trade's direction, <= 20 = wrong end (as the card)
  stretch      gap / spread ATR at the signal
  speed        gap change over the last hour / spread ATR (how fast it built)
  age          hours since the gap was last under half the entry level (how long it has been building)
  vol regime   spread ATR quartile (quiet vs busy spread)
  hour / weekday (Chicago)
Many cuts are looked at: anything that seems to matter is a lead to pre-register, not a rule.
"""
import numpy as np
import pandas as pd

from core_quant.config import ROOT
from strategies.bean_divergence.fair_value import load, session_label
from strategies.bean_divergence.ledger import signal_table
from strategies.bean_divergence.spread_backtest import FULL_COST, HOUR, spread_trades
from strategies.crush_strategy.data_ingest import build_bars


def hours_building(side_gap: np.ndarray, level: np.ndarray, b: int) -> float:
    """Hours since the gap (in the signal's direction) was last below half the entry level, up to bar b."""
    below = np.flatnonzero(side_gap[:b + 1] < 0.5 * level[:b + 1])
    return (b - below[-1]) / HOUR if len(below) else np.nan


def table(t: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = {}
    for key, g in t.groupby(by, observed=True):
        rows[key] = {"trades": len(g), "net/trade": g["net"].mean(), "se": g["net"].std() / np.sqrt(len(g)),
                     "win": (g["net"] > 0).mean(), **{f"net {h}": part["net"].mean() for h, part in g.groupby("half")}}
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    # self-check: gap 1, 6, 8, 9 vs level 10: last under 5 at bar 0 -> 3 bars ago = 0.75 h at bar 3
    assert hours_building(np.array([1.0, 6, 8, 9]), np.full(4, 10.0), 3) == 0.75

    pd.set_option("display.width", 220)
    cfg = load()
    bars = build_bars(ROOT / cfg.data_path, cfg.research.bar_minutes)
    card = signal_table(bars)
    dev = ((bars["trading_date"] >= pd.Timestamp(cfg.split.development_start))
           & (bars["trading_date"] < pd.Timestamp(cfg.split.holdout_start))).values
    t = spread_trades(bars, card, dev)
    g, level, pos = card["gap"].values, card["entry_level"].values, card["day_position"].values
    session = session_label(bars.index, bars["session_type"])
    chicago = bars.index.tz_convert("America/Chicago")

    b, side = t["bar"].values, t["side"].values
    t["net"] = t["TB16 gross"] - FULL_COST
    t["result"] = np.where(t["net"] > 0, "winner", "loser")
    t["session"] = session[b]
    t["driver"] = [card["driver_short" if s > 0 else "driver_long"].iloc[i] for i, s in zip(b, side)]
    t["day end"] = np.where(np.where(side > 0, pos[b], 1 - pos[b]) <= 0.2, "wrong end (<=20)", "rest")
    t["stretch"] = t["gap"] / t["spread_atr"]
    t["speed"] = side * (g[b] - g[b - HOUR]) / t["spread_atr"]
    t["age (h)"] = [hours_building(s * g, level, i) for i, s in zip(b, side)]
    t["side name"] = np.where(side > 0, "short beans (rich)", "long beans (cheap)")
    t["hour"] = pd.cut(chicago.hour[b] + chicago.minute[b] / 60, [0, 7.75, 13.33, 19, 24], right=False,
                       labels=["00-07:45 overnight", "07:45-13:20 US day", "13:20-19:00 (closed)", "19:00-24 Asia open"])
    t["weekday"] = chicago.day_name()[b]
    t["stretch q"] = pd.qcut(t["stretch"], 4, labels=["Q1 small", "Q2", "Q3", "Q4 stretched"])
    t["speed q"] = pd.qcut(t["speed"], 4, labels=["Q1 slow build", "Q2", "Q3", "Q4 fast build"])
    t["age q"] = pd.cut(t["age (h)"], [0, 0.5, 1, 3, np.inf], right=False,
                        labels=["< 30 min (snap)", "30-60 min", "1-3 h", "3 h+ (slow build)"])
    t["vol q"] = pd.qcut(t["spread_atr"], 4, labels=["Q1 quiet spread", "Q2", "Q3", "Q4 busy spread"])
    t["beans share"] = t["TB16 beans"]                                     # outcome: beans leg P&L at exit
    t["products share"] = t["TB16 gross"] - t["TB16 beans"]

    print(f"{len(t)} development spread trades (TB16), net {t['net'].mean():+.2f} t at full cost, win {(t['net'] > 0).mean():.0%}\n")
    features = ["stretch", "speed", "age (h)", "spread_atr", "gap"]
    print("medians, winners vs losers (at the signal):")
    print(t.groupby("result")[features].median().round(2).to_string(), "\n")
    print("OUTCOME - who moved, mean ticks at exit (beans leg vs meal + oil legs), by result and exit:")
    print(t.groupby(["result", "TB16 why"])[["beans share", "products share", "TB16 gross"]].agg("mean").round(2).to_string(), "\n")
    for by in ["session", "hour", "driver", "day end", "side name", "stretch q", "speed q", "age q", "vol q", "weekday"]:
        print(f"--- by {by}")
        print(table(t, by).round(2).to_string(), "\n")
    print("--- vol regime x stretch (net/trade | trades): are 'quiet' and 'stretched' the same trades?")
    print(t.pivot_table(index="vol q", columns="stretch q", values="net", aggfunc=["mean", "count"], observed=True).round(2).to_string(), "\n")
    print("--- vol regime x speed (net/trade)")
    print(t.pivot_table(index="vol q", columns="speed q", values="net", aggfunc="mean", observed=True).round(2).to_string(), "\n")
    print("correlations at the signal:")
    print(t[["stretch", "speed", "spread_atr", "gap"]].corr(method="spearman").round(2).to_string())
