"""
spread_exit_study.py
--------------------
The card's OUTRIGHT beans trade, but managed by the SPREAD: exit when the mispricing has corrected in prices (spread
target) or has grown (spread stop). Development only (Jan 2021 - Nov 2024), 15-min bars as the ledger.

    python -m strategies.bean_divergence.spread_exit_study

Fixed BEFORE the run (trader + Claude, 2026-12-15):
  entry     the card's signal (gap >= max(9, 0.5 ATR), re-arm 0.5, session reset); beans at the next bar's open.
  spread    beans vs meal + oil in the Kalman elasticities frozen at the signal, P&L from the entry open in ZS ticks
            (+ = the mispricing corrected in PRICES; fair value drifting does not count). Checked on 15-min closes.
  spread ATR  spread_backtest.spread_atr_of (1 h range of the gap, trailing 28 days) at the signal bar.
  BASE      the card: stop max(14, 1.0 ATR) stop-market 1 tick worse, target max(9, 1.0 ATR) touch limit.
  SPREAD-ATR s   exit the beans at the close where spread P&L >= +1.0 spread ATR, or <= -s spread ATR (s = 1.0, 1.5);
  SPREAD-FAIR s  exit where spread P&L >= the gap at the signal (the whole gap closed in prices), or <= -s spread ATR.
            All spread variants: no beans target; the card's beans stop stays as a backstop (checked first, intrabar).
            Spread exits fill at that bar's beans close. No time stop. 1 tick round-trip cost on every trade.
  PASS      paired per-trade difference vs BASE > 0 in BOTH halves and t >= 2.5 (4 variants). Reported alongside, as
            the trader's real question: average win / loss, worst trade, hold, daily Sharpe and max drawdown.
"""
import numpy as np
import pandas as pd

from core_quant.config import ROOT
from strategies.bean_divergence.fair_value import TICK_CENTS, crush_hedge, half_label, load
from strategies.bean_divergence.ledger import managed_exit as run, signal_table
from strategies.bean_divergence.triggers import TICK_USD, gap_events, spread_atr_of
from strategies.crush_strategy.data_ingest import build_bars

VARIANTS = {"BASE": None, "SPREAD-ATR 1.0": ("atr", 1.0), "SPREAD-ATR 1.5": ("atr", 1.5),
            "SPREAD-FAIR 1.0": ("fair", 1.0), "SPREAD-FAIR 1.5": ("fair", 1.5)}


if __name__ == "__main__":
    # self-check: a short at 100 (side +1), stop 4 t, spread hits its +2 target on the 2nd close at beans 99.5 -> +2 - 1
    o_, h_, l_, c_ = (np.array(x) for x in ([100.0, 99.8], [100.1, 99.9], [99.7, 99.4], [99.8, 99.5]))
    out = run(o_, h_, l_, c_, np.array([1.0, 2.5]), 0, 1, 4, 4, 2.0, 2.0, 1.0)
    assert out[1] == 1.0 and out[2] == "spread target" and out[3] == 2

    cfg = load()
    r = cfg.research
    bars = build_bars(ROOT / cfg.data_path, r.bar_minutes)
    card = signal_table(bars)
    hedge = crush_hedge(bars, True, r.bar_minutes, r.kalman_drift_per_15_minutes)
    satr = spread_atr_of(card["gap"])
    o, h, l, c = (bars[f"ZS_adj_{k}"].values for k in ("open", "high", "low", "close"))
    lo = {leg: np.log(bars[f"{leg}_adj_open"].values) for leg in ("ZS", "ZM", "ZL")}
    lc = {leg: np.log(bars[f"{leg}_adj_close"].values) for leg in ("ZS", "ZM", "ZL")}
    g, sid = card["gap"].values, bars["session_id"].values
    dev = ((bars["trading_date"] >= pd.Timestamp(cfg.split.development_start))
           & (bars["trading_date"] < pd.Timestamp(cfg.split.holdout_start))).values
    half = half_label(bars["trading_date"])
    day = bars.index.tz_convert(None).normalize()
    days = pd.bdate_range(day[dev][0], day[dev][-1])

    rows, pos = [], card["day_position"].values
    for b, side in gap_events(g, card["entry_level"].values, sid, r.rearm_share):
        if not dev[b] or np.isnan(card["atr"].iloc[b]) or np.isnan(satr[b]) or b + 1 >= len(bars) or sid[b + 1] != sid[b]:
            continue
        e = b + 1
        end = min(e + 20_000, len(bars))
        bm, bo = hedge["beta_meal"].iloc[e], hedge["beta_oil"].iloc[e]
        beans_leg = -side * (lc["ZS"][e:end] - lo["ZS"][e])
        spread = (beans_leg + side * (bm * (lc["ZM"][e:end] - lo["ZM"][e]) + bo * (lc["ZL"][e:end] - lo["ZL"][e]))) * o[e] / TICK_CENTS
        row = {"half": half[b], "wrong end": (pos[b] if side > 0 else 1 - pos[b]) <= 0.2}
        st, tt = card["stop_ticks"].iloc[b], card["target_ticks"].iloc[b]
        for name, rule in VARIANTS.items():
            if rule is None:
                out = run(o, h, l, c, None, e, side, st, tt, 0, 0, r.cost_ticks)
            else:
                kind, s_mult = rule
                target = satr[b] if kind == "atr" else side * g[b]
                out = run(o, h, l, c, spread, e, side, st, tt, target, s_mult * satr[b], r.cost_ticks)
            if out is None:
                row = None
                break
            row[name], row[f"{name} why"], row[f"{name} bars"] = out[1], out[2], out[3]
            row[f"{name} steps"] = out[0]
        if row:
            rows.append(row)
    weeks = len(days) / 5

    def report(t: pd.DataFrame, label: str) -> None:
        out = {}
        for name in VARIANTS:
            mtm = np.zeros(len(bars))
            for steps in t[f"{name} steps"]:
                for k, v in steps.items():
                    mtm[k] += v
            x = t[name]
            usd = pd.Series(mtm * TICK_USD).groupby(day).sum().reindex(days, fill_value=0.0)
            eq = usd.cumsum()
            d = x - t["BASE"]
            halves = {hh: d[t["half"] == hh].mean() for hh in ("2021-22", "2023-Nov24")}
            dt = d.mean() / d.std() * np.sqrt(len(d)) if name != "BASE" else np.nan
            out[name] = {"net/trade": x.mean(), "win": (x > 0).mean(), "avg win": x[x > 0].mean(), "avg loss": x[x <= 0].mean(),
                         "worst": x.min(), "median hold h": t[f"{name} bars"].median() / 4,
                         "Sharpe": usd.mean() / usd.std() * np.sqrt(252), "max DD $": (eq - eq.cummax()).min(),
                         "vs BASE": d.mean(), "t": dt, "diff 2021-22": halves["2021-22"], "diff 2023-Nov24": halves["2023-Nov24"],
                         "PASS": name != "BASE" and all(v > 0 for v in halves.values()) and dt >= 2.5}
        pd.set_option("display.width", 240)
        print(f"--- {label}: {len(t)} development trades ({len(t) / weeks:.2f} a week), outright beans, 1 tick cost; ticks per trade\n")
        print(pd.DataFrame(out).T.to_string(float_format=lambda v: f"{v:,.2f}"), "\n")
        print("exit reasons and net per trade by reason:")
        for name in list(VARIANTS)[1:]:
            print(f"  {name}: " + ", ".join(f"{k} {len(gr) / len(t):.0%} ({gr[name].mean():+.2f} t)" for k, gr in t.groupby(f"{name} why")))

    t = pd.DataFrame(rows)
    report(t, "ALL signals")
    report(t[~t["wrong end"]].reset_index(drop=True), "WRONG END (Day % <= 20) LEFT OUT")
