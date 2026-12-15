"""
spread_execution.py
-------------------
The gap traded as a SPREAD with PASSIVE (limit-order) execution, replayed on 1-minute prices, development only
(Jan 2021 - Nov 2024). Also: what the gap does minute by minute around the 15-min signal, and starting to work the
orders INSIDE the signal bar (when the 1-minute gap crosses the level) instead of at the bar's close.

    python -m strategies.bean_divergence.spread_execution

Fixed BEFORE the run (trader + Claude, 2026-12-15):
  signals   CLOSE     the baseline's 15-min signals (gap >= max(9, 0.5 outright ATR), re-arm 0.5, session reset);
                      orders start at the first minute after the signal bar.
            INTRABAR  the same trigger on the 1-minute gap (hedge, level and spread ATR of the last COMPLETED 15-min
                      bar, as intrabar_study); orders start at the next minute.
  position  short beans + long meal and oil in the Kalman elasticities at the signal (reverse when cheap); contracts per
            1 ZS: n_meal = beta_meal x ZS notional / ZM notional, n_oil likewise (fractional).
  execution MARKET      every leg at the start minute's open, + half a tick of that leg (crossing).
            PASSIVE N   (N = 5, 15 minutes) every leg rests a limit at its start-minute open; filled only when that leg
                        trades 1 tick THROUGH it (queue). After N minutes: no leg filled -> no trade (0); some filled ->
                        the rest bought / sold at the next minute's open + half a tick (the algo crosses to finish).
  exits     checked on 1-minute closes from the minute the spread is complete; stop 1.0 x spread ATR, target 1.0 x
            spread ATR (spread_atr_of the 15-min gap), no time limit. Stop: market (+ half a tick per leg). Target:
            passive at that close for PASSIVE (no slippage), market for MARKET.
  fees      $2.00 per contract per side, every leg, entry and exit (an assumption: exchange + clearing + broker).
  PASS      per SIGNAL (no trade = 0) net > 0 in BOTH halves AND t >= 2.5 (6 variants).
  Reported: fill / completion rates, legs chased, what MARKET made on the signals PASSIVE missed (adverse selection).
"""
import numpy as np
import pandas as pd

from core_quant.config import ROOT
from strategies.bean_divergence.entry_study import minute_bars
from strategies.bean_divergence.fair_value import TICK_CENTS, crush_hedge, half_label, load
from strategies.bean_divergence.ledger import signal_table
from strategies.bean_divergence.spread_backtest import spread_atr_of
from strategies.bean_divergence.triggers import find_triggers, gap_events
from strategies.crush_strategy.data_ingest import build_bars

LEGS = ("ZS", "ZM", "ZL")
TICK = {"ZS": 0.25, "ZM": 0.10, "ZL": 0.01}               # price units of the raw contract
TICK_USD = {"ZS": 12.50, "ZM": 10.00, "ZL": 6.00}
NOTIONAL_PER_PRICE = {"ZS": 50.0, "ZM": 100.0, "ZL": 600.0}  # $ per 1 unit of quoted price (c/bu, $/ton, c/lb)
FEE_USD, PASSIVE_N, CAP_MINUTES = 2.00, (5, 15), 60_000
AROUND = [-15, -10, -5, -2, -1, 0, 1, 2, 5, 10, 15, 30, 60]


def passive_fills(high: dict, low: dict, start: int, price: dict, direction: dict, tick: dict, n: int) -> dict:
    """Minute each leg's limit fills within [start, start + n), or None. direction +1 = buy (needs a trade 1 tick
    below the limit), -1 = sell (1 tick above)."""
    out = {}
    for leg in price:
        if direction[leg] > 0:
            hit = low[leg][start:start + n] <= price[leg] - tick[leg]
        else:
            hit = high[leg][start:start + n] >= price[leg] + tick[leg]
        out[leg] = start + int(np.argmax(hit)) if hit.any() else None
    return out


if __name__ == "__main__":
    # self-check: a buy limit at 10 (tick 1) fills when a low of 9 prints, a sell never fills
    lo_, hi_ = {"A": np.array([10.0, 9.5, 9.0]), "B": np.array([5.0, 5.0, 5.0])}, {"A": np.zeros(3), "B": np.array([5.5, 5.5, 5.5])}
    assert passive_fills(hi_, lo_, 0, {"A": 10.0, "B": 5.0}, {"A": 1, "B": -1}, {"A": 1.0, "B": 1.0}, 3) == {"A": 2, "B": None}

    cfg = load()
    r = cfg.research
    bars = build_bars(ROOT / cfg.data_path, r.bar_minutes)
    card = signal_table(bars)
    hedge = crush_hedge(bars, True, r.bar_minutes, r.kalman_drift_per_15_minutes)       # row k: state after bar k-1
    satr = spread_atr_of(card["gap"])
    mins = minute_bars(ROOT / cfg.data_path)
    O = {leg: mins[f"{leg}_adj_open"].values for leg in LEGS}
    H = {leg: mins[f"{leg}_adj_high"].values for leg in LEGS}
    L = {leg: mins[f"{leg}_adj_low"].values for leg in LEGS}
    C = {leg: mins[f"{leg}_adj_close"].values for leg in LEGS}
    factor = {leg: C[leg] / mins[f"{leg}_close"].values for leg in LEGS}                 # adjusted / raw price
    raw = {leg: mins[f"{leg}_close"].values for leg in LEGS}
    logC = {leg: np.log(C[leg]) for leg in LEGS}
    msid = mins["session_id"].values

    # the minute gap (intrabar_study): hedge of the last completed bar while inside bar k
    k = np.minimum(bars.index.searchsorted(mins.index, side="left"), len(bars) - 1)
    hk = hedge.iloc[k]
    mgap = (logC["ZS"] - (hk["alpha"].values + hk["beta_meal"].values * logC["ZM"] + hk["beta_oil"].values * logC["ZL"])) \
        * C["ZS"] / TICK_CENTS
    last_minute = mins.index.isin(bars.index)
    assert np.allclose(mgap[last_minute], card["gap"].reindex(mins.index[last_minute]).values, equal_nan=True)
    prev = np.where(last_minute, k, np.maximum(k - 1, 0))                                # the last bar KNOWN at that minute
    dev = ((bars["trading_date"] >= pd.Timestamp(cfg.split.development_start))
           & (bars["trading_date"] < pd.Timestamp(cfg.split.holdout_start))).values
    half = half_label(bars["trading_date"])
    first_after = mins.index.searchsorted(bars.index, side="right")
    sid = bars["session_id"].values

    # signals as (start minute, side, the bar whose hedge / spread ATR is used, the trigger minute)
    events = {"CLOSE": [], "INTRABAR": []}
    for b, side in gap_events(card["gap"].values, card["entry_level"].values, sid, r.rearm_share):
        if dev[b] and b + 1 < len(bars) and sid[b + 1] == sid[b] and not np.isnan(card["atr"].iloc[b]) and not np.isnan(satr[b]):
            events["CLOSE"].append((first_after[b], side, b, first_after[b] - 1))
    level = card["entry_level"].values[prev]
    ratio = np.where(dev[prev] & ~np.isnan(satr[prev]), mgap / level, np.nan)
    for m, side in find_triggers(ratio, msid, 1.0, r.rearm_share):
        if m + 1 < len(msid) and msid[m + 1] == msid[m]:
            events["INTRABAR"].append((m + 1, side, prev[m], m))

    # ---- around the signal: the gap minute by minute, in the signal's direction (+ = still dislocated)
    print("gap around the trigger (ticks, signal direction), mean over signals; minute 0 = the trigger minute's close")
    around = {}
    for name, ev in events.items():
        trig = np.array([e[3] for e in ev]); sides = np.array([e[1] for e in ev])
        around[name] = {off: np.nanmean(sides * mgap[np.clip(trig + off, 0, len(mgap) - 1)]) for off in AROUND}
    print(pd.DataFrame(around).T.round(2).to_string())
    pos_in_bar = [(e[3] - first_after[prev[e[3]]]) if not last_minute[e[3]] else 14 for e in events["INTRABAR"]]
    print(f"INTRABAR triggers: {len(events['INTRABAR'])} vs CLOSE {len(events['CLOSE'])}; minute of the 15-min bar "
          f"(0-14) median {np.median(pos_in_bar):.0f}\n")

    def trade(start: int, side: int, b: int, mode: str) -> dict | None:
        """One spread trade. mode MARKET or PASSIVE<n>. Net ZS ticks per 1 ZS contract equivalent."""
        bm, bo = hedge["beta_meal"].iloc[b + 1], hedge["beta_oil"].iloc[b + 1]          # known at the signal
        zs_notional = raw["ZS"][start] * NOTIONAL_PER_PRICE["ZS"]
        n = {"ZS": 1.0, "ZM": bm * zs_notional / (raw["ZM"][start] * NOTIONAL_PER_PRICE["ZM"]),
             "ZL": bo * zs_notional / (raw["ZL"][start] * NOTIONAL_PER_PRICE["ZL"])}
        half_tick = {leg: 0.5 * TICK_USD[leg] * n[leg] / TICK_USD["ZS"] for leg in LEGS}  # ZS ticks
        fees = 2 * FEE_USD * sum(n.values()) / TICK_USD["ZS"]
        direction = {"ZS": -side, "ZM": side, "ZL": side}
        price = {leg: O[leg][start] for leg in LEGS}
        cost, chased = fees, 0
        if mode == "MARKET":
            fill_price, done = price, start
            cost += sum(half_tick.values())
        else:
            nmin = int(mode[7:])
            fills = passive_fills(H, L, start, price, direction, {leg: TICK[leg] * factor[leg][start] for leg in LEGS}, nmin)
            if all(f is None for f in fills.values()) or start + nmin >= len(msid):
                return None
            fill_price, done = dict(price), max(f for f in fills.values() if f is not None)
            for leg, f in fills.items():
                if f is None:
                    fill_price[leg] = O[leg][start + nmin]
                    cost += half_tick[leg]
                    chased += 1
                    done = start + nmin
        end = min(done + CAP_MINUTES, len(msid))
        scale = fill_price["ZS"] / TICK_CENTS
        pnl = -side * ((logC["ZS"][done:end] - np.log(fill_price["ZS"])) - bm * (logC["ZM"][done:end] - np.log(fill_price["ZM"]))
                       - bo * (logC["ZL"][done:end] - np.log(fill_price["ZL"]))) * scale
        stop_hit, target_hit = pnl <= -satr[b], pnl >= satr[b]
        s = int(np.argmax(stop_hit)) if stop_hit.any() else None
        t = int(np.argmax(target_hit)) if target_hit.any() else None
        if s is None and t is None:
            return {"net": np.nan}
        if t is None or (s is not None and s <= t):
            return {"net": pnl[s] - cost - sum(half_tick.values()), "chased": chased, "why": "stop"}
        exit_cost = sum(half_tick.values()) if mode == "MARKET" else 0.0
        return {"net": pnl[t] - cost - exit_cost, "chased": chased, "why": "target"}

    modes = ["MARKET"] + [f"PASSIVE{n}" for n in PASSIVE_N]
    weeks = len(pd.bdate_range(bars.index[dev][0].date(), bars.index[dev][-1].date())) / 5
    results = {}
    for name, ev in events.items():
        rows = []
        for start, side, b, _ in ev:
            row = {"half": half[b]}
            for mode in modes:
                out = trade(start, side, b, mode)
                row[mode] = 0.0 if out is None else out["net"]
                row[f"{mode} filled"] = out is not None
                row[f"{mode} chased"] = np.nan if out is None else out.get("chased", 0)
            rows.append(row)
        t = pd.DataFrame(rows).dropna(subset=modes)
        for mode in modes:
            x, filled = t[mode], t[f"{mode} filled"]
            halves = {h: x[t["half"] == h].mean() for h in ("2021-22", "2023-Nov24")}
            tstat = x.mean() / x.std() * np.sqrt(len(x))
            xf = x[filled]
            results[(name, mode)] = {
                "signals/wk": len(t) / weeks, "filled": filled.mean(), "legs chased": t.loc[filled, f"{mode} chased"].mean(),
                "net/signal": x.mean(), "t": tstat, "net/filled": xf.mean(), "hit": (xf > 0).mean(),
                "avg win": xf[xf > 0].mean(), "avg loss": xf[xf <= 0].mean(),
                "MARKET on missed": t.loc[~filled, "MARKET"].mean() if (~filled).any() else np.nan,
                "2021-22": halves["2021-22"], "2023-Nov24": halves["2023-Nov24"],
                "PASS": all(v > 0 for v in halves.values()) and tstat >= 2.5}
    pd.set_option("display.width", 240)
    print("--- per 1 ZS contract equivalent, ticks; a missed passive signal = 0; fees $2 / contract / side included")
    print(pd.DataFrame(results).T.to_string(float_format=lambda v: f"{v:,.2f}"))
