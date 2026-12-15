"""
spread_backtest.py
------------------
The bean gap traded as a SPREAD, with costs, on development only (Jan 2021 - Nov 2024). spread_diagnostic showed the
gap reverts (gross) while the outright broke in 2025; this asks whether the spread pays after costs, and how its gap
sizes and risk compare with the outright's.

    python -m strategies.bean_divergence.spread_backtest

Fixed BEFORE the run (trader + Claude, 2026-12-15):
  signals   the baseline's (gap >= max(9, 0.5 outright ATR), re-arm 0.5, new session resets) - unchanged.
  position  short beans, long meal + oil in the Kalman elasticities FROZEN at the signal (the reverse when cheap);
            every leg at the next bar's open. P&L in ZS ticks per 1 ZS contract equivalent (hedge legs fractional).
  spread ATR  the spread's own risk unit: the 1-hour range of the gap (4 bars of 15-min closes), averaged over the
            trailing 28 calendar days (about 20 trading days), known at the signal close.
  exits     checked on 15-min CLOSES (a 3-leg spread has no reliable intrabar high / low), exit at that close:
     ATR      stop 1.0 x spread ATR, target 1.0 x spread ATR, no time limit (the outright's rule, in spread units).
     TB16     triple barrier: the ATR barriers plus a 16-hour time barrier (64 bars).
     FAIR16   exit when the gap reaches fair value (crosses 0), stop 1.0 x spread ATR, 16-hour time barrier.
  costs     1 tick per leg round trip: ZS 0.25 + ZM 0.22 + ZL 0.11 c/bu = 0.58 c = 2.32 ZS ticks (the crush study's
            TICK_COST_CENTS). Half cost (1.16 t: legging passively / listed crush spread) reported, not judged.
  PASS (per variant): net per trade at FULL cost > 0 in BOTH development halves and t >= 2.0.
  Descriptive (no verdict): gap-size distribution (ticks and in spread ATRs), and gross 16 h spread edge by gap size.
2024-12 onward is NOT used here.
"""
import numpy as np
import pandas as pd

from core_quant.config import ROOT
from strategies.bean_divergence.fair_value import TICK_CENTS, crush_hedge, half_label, load
from strategies.bean_divergence.ledger import signal_table
from strategies.bean_divergence.triggers import TICK_USD, gap_events, spread_atr_of
from strategies.crush_strategy.data_ingest import build_bars
from strategies.crush_strategy.strategy import TICK_COST_CENTS

FULL_COST = TICK_COST_CENTS / TICK_CENTS              # 2.32 ZS ticks
HOUR, TIME_BARS, MAX_BARS = 4, 64, 20_000
VARIANTS = {"ATR": (False, None), "TB16": (False, TIME_BARS), "FAIR16": (True, TIME_BARS)}


def exit_at(pnl: np.ndarray, side_gap: np.ndarray, stop: float, target: float, horizon: int | None,
            fair_exit: bool) -> tuple[int, str] | None:
    """First close (index into pnl) where the trade exits, and why. pnl = open P&L at each close since entry,
    side_gap = gap in the signal's direction (+ = still dislocated). None = never closed."""
    n = len(pnl) if horizon is None else min(horizon, len(pnl))
    hit_target = (side_gap[:n] <= 0) if fair_exit else (pnl[:n] >= target)
    for k in range(n):
        if pnl[k] <= -stop:
            return k, "stop"                                  # stop first if both on one close
        if hit_target[k]:
            return k, "fair" if fair_exit else "target"
    if horizon is not None and len(pnl) >= horizon:
        return horizon - 1, "time"
    return None


def spread_trades(bars: pd.DataFrame, card: pd.DataFrame, keep: np.ndarray) -> pd.DataFrame:
    """Every baseline signal on a bar where keep is True, traded as the spread under each VARIANT (gross ticks)."""
    r = load().research
    hedge = crush_hedge(bars, True, r.bar_minutes, r.kalman_drift_per_15_minutes)     # row b: state after bar b-1
    gap = card["gap"]
    spread_atr = spread_atr_of(gap)
    lo = {leg: np.log(bars[f"{leg}_adj_open"].values) for leg in ("ZS", "ZM", "ZL")}
    lc = {leg: np.log(bars[f"{leg}_adj_close"].values) for leg in ("ZS", "ZM", "ZL")}
    sid, g = bars["session_id"].values, gap.values
    half = half_label(bars["trading_date"])
    trades = []
    for b, side in gap_events(g, card["entry_level"].values, sid, r.rearm_share):
        if not keep[b] or np.isnan(card["atr"].iloc[b]) or np.isnan(spread_atr[b]) or b + 1 >= len(bars) or sid[b + 1] != sid[b]:
            continue
        e = b + 1
        end = min(e + MAX_BARS, len(bars))
        bm, bo = hedge["beta_meal"].iloc[e], hedge["beta_oil"].iloc[e]                 # known at the signal close
        scale = bars["ZS_adj_open"].iloc[e] / TICK_CENTS
        beans = -side * (lc["ZS"][e:end] - lo["ZS"][e]) * scale
        pnl = beans + side * (bm * (lc["ZM"][e:end] - lo["ZM"][e]) + bo * (lc["ZL"][e:end] - lo["ZL"][e])) * scale
        row = {"bar": b, "side": side, "half": half[b], "gap": side * g[b], "spread_atr": spread_atr[b],
               "outright_atr": card["atr"].iloc[b], "gross16": pnl[TIME_BARS - 1] if len(pnl) >= TIME_BARS else np.nan}
        for name, (fair, horizon) in VARIANTS.items():
            done = exit_at(pnl, side * g[e:end], spread_atr[b], spread_atr[b], horizon, fair)
            if done is None:
                row = None
                break
            k, why = done
            row[f"{name} gross"], row[f"{name} why"], row[f"{name} bars"] = pnl[k], why, k + 1
            row[f"{name} beans"] = beans[k]                                            # the beans leg's share
            row[f"{name} path"] = (e, np.diff(pnl[:k + 1], prepend=0.0))                # MTM steps per close
        if row:
            trades.append(row)
    return pd.DataFrame(trades)


if __name__ == "__main__":
    # self-check: stop 5, target 5, horizon 3
    p = np.array([1.0, -6.0, 7.0])
    assert exit_at(p, np.ones(3), 5, 5, 3, False) == (1, "stop")
    assert exit_at(np.array([1.0, 2.0, 6.0]), np.ones(3), 5, 5, 3, False) == (2, "target")
    assert exit_at(np.array([1.0, 2.0, 3.0, 9.0]), np.ones(4), 5, 5, 3, False) == (2, "time")
    assert exit_at(np.array([1.0, 2.0]), np.array([3.0, -0.1]), 5, 5, 3, True) == (1, "fair")
    assert exit_at(np.array([1.0, 2.0]), np.ones(2), 5, 5, None, False) is None

    cfg = load()
    r = cfg.research
    bars = build_bars(ROOT / cfg.data_path, r.bar_minutes)
    card = signal_table(bars)
    g = card["gap"].values
    dev = ((bars["trading_date"] >= pd.Timestamp(cfg.split.development_start))
           & (bars["trading_date"] < pd.Timestamp(cfg.split.holdout_start))).values
    day = bars.index.tz_convert(None).normalize()
    days = pd.bdate_range(day[dev][0], day[dev][-1])
    t = spread_trades(bars, card, dev)
    weeks = len(days) / 5

    # ---- gap sizes: how the spread behaves next to the outright
    all_dev = pd.Series(np.abs(g[dev])).dropna()
    print(f"development: {len(t)} signals, {len(t) / weeks:.2f} a week; cost {FULL_COST:.2f} t full / {FULL_COST / 2:.2f} half\n")
    q = [0.25, 0.5, 0.75, 0.9, 0.99]
    print("gap size, ticks (|gap| on every development bar vs at the signals) and the risk units:")
    print(pd.DataFrame({"|gap| all bars": all_dev.quantile(q), "gap at signal": t["gap"].quantile(q),
                        "spread ATR (1 h)": t["spread_atr"].quantile(q), "outright ATR (1 h)": t["outright_atr"].quantile(q),
                        "gap / spread ATR": (t["gap"] / t["spread_atr"]).quantile(q)}).round(2).to_string(), "\n")
    bucket = pd.cut(t["gap"], [0, 10, 12, 15, 20, np.inf], right=False)
    print("gross spread P&L 16 h after entry, by gap size at the signal (cost to clear: 2.32 t full):")
    print(t.groupby(bucket, observed=True)["gross16"].agg(signals="count", mean="mean", hit=lambda s: (s > 0).mean(),
                                                          sd="std").round(2).to_string(), "\n")
    rel = pd.cut(t["gap"] / t["spread_atr"], [0, 1, 1.5, 2, 3, np.inf], right=False)
    print("the same, by gap in spread ATRs:")
    print(t.groupby(rel, observed=True)["gross16"].agg(signals="count", mean="mean", hit=lambda s: (s > 0).mean()).round(2).to_string(), "\n")

    # ---- the backtest
    def book(name: str, cost: float) -> dict:
        net = t[f"{name} gross"] - cost
        mtm = np.zeros(len(bars))
        for (e, steps), c in zip(t[f"{name} path"], [cost] * len(t)):
            mtm[e:e + len(steps)] += steps
            mtm[e + len(steps) - 1] -= c
        usd = pd.Series(mtm * TICK_USD).groupby(day).sum().reindex(days, fill_value=0.0)
        eq = usd.cumsum()
        halves = {h: round((part[f"{name} gross"] - cost).mean(), 2) for h, part in t.groupby("half")}
        tstat = net.mean() / net.std() * np.sqrt(len(net))
        return {"net/trade (t)": net.mean(), "t-stat": tstat, "hit": (net > 0).mean(),
                "avg win": net[net > 0].mean(), "avg loss": net[net <= 0].mean(),
                "2021-22": halves["2021-22"], "2023-Nov24": halves["2023-Nov24"],
                "median hold (h)": t[f"{name} bars"].median() / HOUR, "trades/week": len(t) / weeks,
                "net $": usd.sum(), "Sharpe": usd.mean() / usd.std() * np.sqrt(252), "max DD $": (eq - eq.cummax()).min(),
                "PASS": all(v > 0 for v in halves.values()) and tstat >= 2.0}

    for label, cost in [("FULL cost 2.32 t (verdict)", FULL_COST), ("HALF cost 1.16 t (descriptive)", FULL_COST / 2),
                        ("GROSS (descriptive)", 0.0)]:
        print(f"--- {label}, per 1 ZS contract equivalent")
        print(pd.DataFrame({n: book(n, cost) for n in VARIANTS}).T.to_string(float_format=lambda x: f"{x:,.2f}"), "\n")
    print("exit reasons:")
    print(pd.DataFrame({n: t[f"{n} why"].value_counts(normalize=True) for n in VARIANTS}).fillna(0).round(2).to_string())
