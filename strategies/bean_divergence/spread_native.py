"""
spread_native.py
----------------
The gap traded as a SPREAD with the spread's OWN signals: entry, stop and target all in spread ATRs (not the outright
beans ATR). Development only (Jan 2021 - Nov 2024). No time barrier.

    python -m strategies.bean_divergence.spread_native

Fixed BEFORE the run (trader + Claude, 2026-12-15):
  signal    gap >= K x spread ATR (K = 1.0, 1.5), re-arm when the gap falls under half that, a new session resets.
            spread ATR = 1 h range of the gap, trailing 28 days (spread_backtest.spread_atr_of), known at the close.
  position  short beans, long meal + oil in the Kalman elasticities frozen at the signal (reverse when cheap), every
            leg at the next bar's open; P&L in ZS ticks per 1 ZS contract equivalent.
  exits     on 15-min closes, exit at that close, stop first if both on one close, NO time barrier:
     FAIR s      target = the gap reaches fair value (crosses 0), stop s x spread ATR, s = 1.0 / 1.5 / 2.0
     ATR s/t     stop s x spread ATR, target t x spread ATR, s = 1.0 / 1.5 / 2.0, t = 0.5 / 1.0 / 1.5
  cost      2.32 ZS ticks round trip (1 tick per leg), half cost shown, not judged.
  PASS      net per trade at full cost > 0 in BOTH halves AND t >= 3.0 (24 configurations tried: 2.0 is not enough).
  Diagnostic (no verdict): of the trades STOPPED out, how many saw the gap reach fair value within 16 h after the
  stop, and what holding to fair value (no stop) would have made on them.
"""
import numpy as np
import pandas as pd

from core_quant.config import ROOT
from strategies.bean_divergence.fair_value import TICK_CENTS, crush_hedge, half_label, load
from strategies.bean_divergence.ledger import signal_table
from strategies.bean_divergence.spread_backtest import FULL_COST, HOUR, MAX_BARS, exit_at, spread_atr_of
from strategies.bean_divergence.triggers import TICK_USD, gap_events
from strategies.crush_strategy.data_ingest import build_bars

ENTRY_K = [1.0, 1.5]
STOPS, TARGETS = [1.0, 1.5, 2.0], [0.5, 1.0, 1.5]
EXITS = [(f"FAIR s{s}", s, None) for s in STOPS] + [(f"ATR s{s}/t{t}", s, t) for s in STOPS for t in TARGETS]
AFTER_STOP = 16 * HOUR

if __name__ == "__main__":
    cfg = load()
    r = cfg.research
    bars = build_bars(ROOT / cfg.data_path, r.bar_minutes)
    card = signal_table(bars)
    hedge = crush_hedge(bars, True, r.bar_minutes, r.kalman_drift_per_15_minutes)     # row b: state after bar b-1
    gap = card["gap"]
    g, satr = gap.values, spread_atr_of(gap)
    lo = {leg: np.log(bars[f"{leg}_adj_open"].values) for leg in ("ZS", "ZM", "ZL")}
    lc = {leg: np.log(bars[f"{leg}_adj_close"].values) for leg in ("ZS", "ZM", "ZL")}
    sid = bars["session_id"].values
    dev = ((bars["trading_date"] >= pd.Timestamp(cfg.split.development_start))
           & (bars["trading_date"] < pd.Timestamp(cfg.split.holdout_start))).values
    half = half_label(bars["trading_date"])
    day = bars.index.tz_convert(None).normalize()
    days = pd.bdate_range(day[dev][0], day[dev][-1])
    weeks = len(days) / 5
    all_gap = np.abs(g[dev & ~np.isnan(g)])

    results, buckets = {}, {}
    for k in ENTRY_K:
        rows, unresolved = [], 0
        for b, side in gap_events(g, k * satr, sid, r.rearm_share):
            if not dev[b] or np.isnan(satr[b]) or b + 1 >= len(bars) or sid[b + 1] != sid[b]:
                continue
            e = b + 1
            end = min(e + MAX_BARS, len(bars))
            bm, bo = hedge["beta_meal"].iloc[e], hedge["beta_oil"].iloc[e]
            scale = bars["ZS_adj_open"].iloc[e] / TICK_CENTS
            pnl = -side * ((lc["ZS"][e:end] - lo["ZS"][e]) - bm * (lc["ZM"][e:end] - lo["ZM"][e])
                           - bo * (lc["ZL"][e:end] - lo["ZL"][e])) * scale
            side_gap = side * g[e:end]
            fair_cross = np.flatnonzero(side_gap <= 0)
            row = {"half": half[b], "gap": side * g[b], "pct": (all_gap < abs(g[b])).mean() * 100,
                   "hold_to_fair": pnl[fair_cross[0]] if len(fair_cross) else np.nan}
            for name, s, t in EXITS:
                done = exit_at(pnl, side_gap, s * satr[b], (t or 0) * satr[b], None, t is None)
                if done is None:
                    row = None
                    break
                j, why = done
                later = np.flatnonzero(side_gap[j + 1:j + 1 + AFTER_STOP] <= 0) if why == "stop" else []
                row[name] = (e, np.diff(pnl[:j + 1], prepend=0.0), why, len(later) > 0)
            if row is None:
                unresolved += 1
                continue
            rows.append(row)
        t_ = pd.DataFrame(rows)
        print(f"entry K = {k}: {len(t_)} signals ({len(t_) / weeks:.2f} a week), {unresolved} never closed (dropped); "
              f"gap at signal median {t_['gap'].median():.1f} t, at the {t_['pct'].median():.0f}th percentile of |gap|")

        for name, s, tgt in EXITS:
            steps = t_[name]
            gross = np.array([x[1].sum() for x in steps])
            why = np.array([x[2] for x in steps])
            for label, cost in [("full", FULL_COST), ("half", FULL_COST / 2)]:
                net = gross - cost
                row = {"trades/wk": len(net) / weeks, "net/trade": net.mean(), "t": net.mean() / net.std() * np.sqrt(len(net)),
                       "hit": (net > 0).mean(), "avg win": net[net > 0].mean(), "avg loss": net[net <= 0].mean()}
                if label == "full":
                    halves = {h: net[(t_["half"] == h).values].mean() for h in ("2021-22", "2023-Nov24")}
                    mtm = np.zeros(len(bars))
                    for e, st, _, _ in steps:
                        mtm[e:e + len(st)] += st
                        mtm[e + len(st) - 1] -= cost
                    usd = pd.Series(mtm * TICK_USD).groupby(day).sum().reindex(days, fill_value=0.0)
                    eq = usd.cumsum()
                    stopped = why == "stop"
                    row |= {"2021-22": halves["2021-22"], "2023-Nov24": halves["2023-Nov24"],
                            "stop %": stopped.mean(), "Sharpe": usd.mean() / usd.std() * np.sqrt(252),
                            "max DD $": (eq - eq.cummax()).min(), "median hold h": np.median([len(x[1]) for x in steps]) / HOUR,
                            "stopped then fair <16h": np.mean([x[3] for x in steps[stopped]]) if stopped.any() else np.nan,
                            "stopped: hold-to-fair net": (t_.loc[stopped, "hold_to_fair"] - cost).mean(),
                            "PASS": all(v > 0 for v in halves.values()) and row["t"] >= 3.0}
                    results[(k, name)] = row
                    buckets[(k, name)] = pd.Series(net).groupby(pd.cut(t_["pct"].values, [0, 80, 90, 95, 99, 100])).mean()
                else:
                    results[(k, name)]["net @half"] = row["net/trade"]
                    results[(k, name)]["t @half"] = row["t"]

    res = pd.DataFrame(results).T
    pd.set_option("display.width", 260)
    cols = ["trades/wk", "net/trade", "t", "hit", "avg win", "avg loss", "2021-22", "2023-Nov24", "Sharpe", "max DD $",
            "median hold h", "stop %", "stopped then fair <16h", "stopped: hold-to-fair net", "net @half", "t @half", "PASS"]
    print("\n--- FULL cost 2.32 t (verdict: > 0 both halves, t >= 3.0); per 1 ZS contract equivalent")
    print(res[cols].to_string(float_format=lambda x: f"{x:,.2f}"))
    print("\n--- net per trade (full cost) by the gap's percentile at the signal (of |gap| on every development bar)")
    print(pd.DataFrame(buckets).T.round(2).to_string())
