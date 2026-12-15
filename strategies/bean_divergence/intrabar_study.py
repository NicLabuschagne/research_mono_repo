"""
intrabar_study.py
-----------------
Can the bean BASELINE act on the gap INSIDE the 15-min bar instead of waiting for its close? Development only
(Jan 2021 - Nov 2024), replayed on 1-minute research data (entry_study's replay: stop before target, stops 1 tick
worse, 1 tick round-trip cost, no time stop).

    python -m strategies.bean_divergence.intrabar_study

Fixed BEFORE the run (trader + Claude, 2026-12-15):
  BAR CLOSE  the baseline: a 15-min close with |gap| >= the entry level; market at the next minute's open.
  INTRABAR   the gap on every 1-minute close, priced with the Kalman hedge known at that moment (the state after the
             last COMPLETED 15-min bar - the same hedge the 15-min close uses), against the entry level, stop and target
             of the last completed bar (its ATR). Same re-arm (half the level) and session reset, on minutes.
             Market at the next minute's open. (Limits are not used: entry_study showed they miss the best trades.)
PASS: INTRABAR earns more net ticks per week than BAR CLOSE AND at least the same net per trade, in BOTH halves
(2021-22, 2023-Nov24). Self-check: at a bar's last minute the minute gap equals the 15-min gap.
"""
import numpy as np
import pandas as pd

from core_quant.config import ROOT
from strategies.bean_divergence.entry_study import minute_bars, run_from
from strategies.bean_divergence.fair_value import TICK_CENTS, crush_hedge, half_label, load
from strategies.bean_divergence.ledger import signal_table
from strategies.bean_divergence.triggers import build, find_triggers, gap_events

if __name__ == "__main__":
    cfg = load()
    r = cfg.research
    bars, _, _, _, _ = build(cfg, live=True)
    card = signal_table(bars)
    hedge = crush_hedge(bars, True, r.bar_minutes, r.kalman_drift_per_15_minutes)      # row k: state after bar k-1
    minutes = minute_bars(ROOT / cfg.data_path)
    mo, mh, ml, mc = (minutes[f"ZS_adj_{k}"].values for k in ("open", "high", "low", "close"))
    msid = minutes["session_id"].values
    dev = (bars["trading_date"] >= pd.Timestamp(cfg.split.development_start)).values
    half = half_label(bars["trading_date"])

    # each minute belongs to the 15-min bar k whose label is the first label >= the minute (labels = a bar's last minute)
    k = bars.index.searchsorted(minutes.index, side="left")
    inside = k < len(bars)
    k = np.where(inside, k, len(bars) - 1)
    h = hedge.iloc[k]
    fair = h["alpha"].values + h["beta_meal"].values * np.log(minutes["ZM_adj_close"].values) \
        + h["beta_oil"].values * np.log(minutes["ZL_adj_close"].values)
    mgap = (np.log(mc) - fair) * mc / TICK_CENTS
    last_minute = minutes.index.isin(bars.index)
    assert np.allclose(mgap[last_minute], card["gap"].reindex(minutes.index[last_minute]).values, equal_nan=True), \
        "minute gap at a bar's last minute must equal the 15-min gap"
    prev = np.maximum(k - 1, 0)                                   # the last COMPLETED bar while inside bar k
    level, stop_t, target_t = (card[col].values[prev] for col in ("entry_level", "stop_ticks", "target_ticks"))
    level = np.where(last_minute, card["entry_level"].values[k], level)   # at the close itself the bar's own level is known
    stop_t = np.where(last_minute, card["stop_ticks"].values[k], stop_t)
    target_t = np.where(last_minute, card["target_ticks"].values[k], target_t)
    mdev, mhalf = dev[k] & inside, half[k]

    def book(events, entry_minute, stops, targets):
        rows = []
        for m, side, when in events:
            f = entry_minute(m)
            if f is None or f >= len(mo) or np.isnan(stops[m]):
                continue
            net = run_from(mo, mh, ml, f, mo[f], side, stops[m], targets[m], r.cost_ticks, False)
            if net is not None:
                rows.append({"half": mhalf[m] if when == "minute" else half[m], "net": net})
        return pd.DataFrame(rows)

    # BAR CLOSE: the baseline's 15-min signals, entered at the first minute after the signal bar
    first_after = minutes.index.searchsorted(bars.index, side="right")
    sid = bars["session_id"].values
    close_events = [(b, s, "bar") for b, s in gap_events(card["gap"].values, card["entry_level"].values, sid, r.rearm_share)
                    if dev[b] and b + 1 < len(bars) and sid[b + 1] == sid[b] and not np.isnan(card["atr"].values[b])]
    base = book(close_events, lambda b: first_after[b], card["stop_ticks"].values, card["target_ticks"].values)

    # INTRABAR: the same trigger logic on the minute gap, entered at the next minute (same session)
    ratio = np.where(np.isnan(level) | ~mdev, np.nan, mgap / level)
    minute_events = [(m, s, "minute") for m, s in find_triggers(ratio, msid, 1.0, r.rearm_share)
                     if m + 1 < len(mo) and msid[m + 1] == msid[m]]
    intra = book(minute_events, lambda m: m + 1, stop_t, target_t)

    weeks = bars.loc[dev, "trading_date"].nunique() / 5
    rows = {}
    for name, t in [("BAR CLOSE", base), ("INTRABAR", intra)]:
        rows[name] = {"trades": len(t), "per week": len(t) / weeks, "net/trade": t["net"].mean(), "win": (t["net"] > 0).mean(),
                      "ticks/week": t["net"].sum() / weeks,
                      **{f"net/trade {h}": g["net"].mean() for h, g in t.groupby("half")},
                      **{f"ticks/week {h}": g["net"].sum() / (weeks / 2) for h, g in t.groupby("half")}}
    table = pd.DataFrame(rows).T
    print(table.round(2).to_string(), "\n")
    ok = all(table.loc["INTRABAR", f"ticks/week {h}"] > table.loc["BAR CLOSE", f"ticks/week {h}"]
             and table.loc["INTRABAR", f"net/trade {h}"] >= table.loc["BAR CLOSE", f"net/trade {h}"] for h in ["2021-22", "2023-Nov24"])
    print(f"VERDICT: {'PASS' if ok else 'FAIL'}")
