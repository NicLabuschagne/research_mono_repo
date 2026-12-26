"""
triggers.py
-----------
One trigger per move of beans away from the crush fair value (the primary signal for the meta-model).

A trigger is the first bar where |z| >= trigger_z (1.645), in any session. The same side cannot fire again until
|z| is back inside rearm_z (0.67); a new session starts fresh. Side +1 = beans rich -> sell, -1 = beans cheap -> buy.
How far the move went (z, gap) is kept as a FEATURE for the meta-model, instead of separate higher levels that would
label the same move several times. Development period only.

    python -m strategies.bean_divergence.triggers                 # live gap (the base)
    python -m strategies.bean_divergence.triggers prior_close     # prior-close gap
    python -m strategies.bean_divergence.triggers stops           # the on-screen stop distance at each trigger
    python -m strategies.bean_divergence.triggers vol             # gap entries and adverse moves in ATR units
    python -m strategies.bean_divergence.triggers context         # 20d / Vol percentiles and buckets at entries
    python -m strategies.bean_divergence.triggers compare         # old z triggers vs the new vol-unit gap entries
    python -m strategies.bean_divergence.triggers targets         # target variants on the vol-unit entries (P&L)

COMPARE (2026-12-14, signal statistics only, no P&L, no costs). Methods: A = the original research triggers (5-min,
drift 0.1, |z| >= 1.645); B = the 15-min baseline z triggers; C = B with |gap| >= 9; D = NEW: |gap| >= max(9, round(0.5
x ATR)). Fixed before the run: D is BETTER when, vs A and B, its mean forward move in the trade's direction at 60 min
in ATR units is higher in BOTH development halves AND its median adverse move per tick of gap is lower.

STOP (2026-12-14, the user's design): a time-of-day normalised hourly ATR (ticks) for the HOUR AFTER the bar.
  hourly range      true range of an hour: high - low of 4 x 15-min bars, stretched to the close before the hour
  time-of-day       for each clock time, an EWMA (span atr_profile_sessions) over PREVIOUS days of the range of the
                    hour that followed that clock time: the normal next-hour range at this time of day
  regime            EWMA (span atr_regime_hours hourly bars) of this market's last hours vs their normal: > 1 = busy
  ATR               normal next-hour range at this time x regime
  stop distance     max(stop_atr_multiple x ATR, stop_floor_ticks); stop price = price +/- that (rich -> above)
"""
import sys

from pathlib import Path

from functools import lru_cache

import numpy as np
import pandas as pd

from core_quant.config import ROOT
from core_quant.terminal.cards import SignalCard, bucket
from strategies.crush_strategy.data_ingest import build_bars

from strategies.bean_divergence.fair_value import (LEGS, TICK_CENTS, BeanConfig, ResearchConfig, adaptive_scale, crush_gap,
                                                   crush_hedge, half_label, load, load_bars, session_label)

TICK_USD = 12.5                                      # one ZS tick on one contract (5,000 bu x 0.25 c)
NINJA_FILE = ROOT / "data" / "raw" / "ninja" / "beans_1min.csv"     # written live by ninja/BeanFeedExport.cs


def find_triggers(z: np.ndarray, session_id: np.ndarray, level: float, rearm: float) -> list[tuple[int, int]]:
    """(bar, side) for the first bar of each excursion beyond +/- level; side +1 = rich, -1 = cheap."""
    events, armed_rich, armed_cheap = [], True, True
    for t in range(len(z)):
        if t > 0 and session_id[t] != session_id[t - 1]:
            armed_rich = armed_cheap = True                    # a new session starts fresh
        if np.isnan(z[t]):
            continue
        if armed_rich and z[t] >= level:
            events.append((t, 1)); armed_rich = False
        elif not armed_rich and z[t] < rearm:
            armed_rich = True
        if armed_cheap and z[t] <= -level:
            events.append((t, -1)); armed_cheap = False
        elif not armed_cheap and z[t] > -rearm:
            armed_cheap = True
    return events


def hourly_range_ticks(bars: pd.DataFrame, hour_bars: int) -> pd.Series:
    """True range of the hour ENDING at each bar, in ZS ticks: the highest high and lowest low of the last hour_bars
    bars, stretched to the close just before that hour, so a jump at the open counts as range."""
    high = bars["ZS_adj_high"].rolling(hour_bars).max()
    low = bars["ZS_adj_low"].rolling(hour_bars).min()
    close_before = bars["ZS_adj_close"].shift(hour_bars)
    return (np.maximum(high, close_before) - np.minimum(low, close_before)) / TICK_CENTS


def time_of_day_profile(values: pd.Series, span_sessions: int) -> pd.Series:
    """For each bar: the EWMA of `values` at the SAME clock time (Chicago) on PREVIOUS days only (today excluded)."""
    clock = (values.index + pd.Timedelta(minutes=1)).tz_convert("America/Chicago").strftime("%H:%M")  # bars end :14
    return values.groupby(clock).transform(lambda v: v.ewm(span=span_sessions, min_periods=span_sessions // 2)
                                           .mean().shift(1))


def next_hour_atr(bars: pd.DataFrame, r: ResearchConfig) -> pd.Series:
    """Expected range (ticks) of the hour AFTER each bar's close, known at that close."""
    hour_bars = 60 // r.bar_minutes
    hourly = hourly_range_ticks(bars, hour_bars)
    normal_now = time_of_day_profile(hourly, r.atr_profile_sessions)
    # the hour after each bar: used ONLY through the profile, i.e. from previous days, which are long finished
    normal_next = time_of_day_profile(hourly.shift(-hour_bars), r.atr_profile_sessions)
    regime = (hourly / normal_now).ewm(span=r.atr_regime_hours * hour_bars, min_periods=hour_bars).mean()
    return normal_next * regime


def stop_distance(atr: pd.Series, r: ResearchConfig) -> pd.Series:
    """Ticks from the entry price to the stop: the ATR multiple rounded to a whole tick, never closer than the floor."""
    return np.maximum(np.round(r.stop_atr_multiple * atr), r.stop_floor_ticks)


def entry_level(atr: pd.Series, r: ResearchConfig) -> pd.Series:
    """Minimum dislocation (ticks) to act on: the ATR multiple rounded to a whole tick, never below the floor."""
    return np.maximum(np.round(r.entry_atr_multiple * atr), r.min_gap_ticks)


def gap_events(gap: np.ndarray, threshold: np.ndarray, session_id: np.ndarray, rearm_share: float) -> list[tuple[int, int]]:
    """(bar, side) the first bar |gap| >= threshold on each side (side +1 = beans rich). The side re-arms once |gap|
    is back inside rearm_share x threshold; a new session starts fresh. Same logic as find_triggers, on gap / threshold."""
    return find_triggers(gap / threshold, session_id, 1.0, rearm_share)


def adverse_until_fair_value(bars: pd.DataFrame, gap: np.ndarray, bar: int, side: int) -> tuple[float, bool, int]:
    """From the close of `bar`, the worst move of ZS against the trade (ticks, highs / lows) until the live gap is
    back at fair value (side x gap <= 0 at a close) or the session ends. Returns (adverse ticks, reached, last bar).
    side +1 = beans rich = short: adverse = up."""
    entry = bars["ZS_adj_close"].values[bar]
    high, low, session = bars["ZS_adj_high"].values, bars["ZS_adj_low"].values, bars["session_id"].values
    worst, t = 0.0, bar + 1
    while t < len(bars) and session[t] == session[bar]:
        move = (high[t] - entry) if side > 0 else (entry - low[t])
        worst = max(worst, move / TICK_CENTS)
        if side * gap[t] <= 0:
            return worst, True, t
        t += 1
    return worst, False, t - 1


def day_position(bars: pd.DataFrame) -> np.ndarray:
    """Per bar: where the close sits in the CBOT trading day's range so far (0 = at the low, 1 = at the high).
    Day % on the card = this in the signal's direction (a short: as is; a long: 1 - it). Development look
    (loss_themes.py, 2026-12-15): signals at the wrong end (Day % <= 20) lost -2.1 t per trade; a lead, not a filter."""
    day = bars["trading_date"]
    high = bars["ZS_adj_high"].groupby(day).cummax().values
    low = bars["ZS_adj_low"].groupby(day).cummin().values
    close = bars["ZS_adj_close"].values
    return np.where(high > low, (close - low) / np.where(high > low, high - low, 1.0), 0.5)


def gap_driver(close: np.ndarray, gap_ticks: np.ndarray, b: int, side: int, bars_back: int) -> str:
    """What opened the gap over the last hour (bars_back bars) into bar b, by SHARE of the move (log returns).
    side +1 = beans rich (short). beans_away = beans' return in the direction that opened the gap; crush_away = fair
    value's return away from beans. "Crush" = the crush moved away MORE than beans did (beans may have moved a little
    the same way, or back); "Beans" = beans did more of it; "-" = neither moved away. Chosen 2026-12-15 (share, 60 min:
    the steadier definition across 30-60 min windows; development: crush-led and not at the wrong end +2.37 t per
    trade, 1.7 a week, vs +0.51 for the rest). A lead, checked once on unused NinjaTrader data (crush_check.py)."""
    if b < bars_back or np.isnan(gap_ticks[b]) or np.isnan(gap_ticks[b - bars_back]):
        return "-"
    fair = close - gap_ticks * TICK_CENTS
    beans_away = side * np.log(close[b] / close[b - bars_back])
    crush_away = -side * np.log(fair[b] / fair[b - bars_back])
    if crush_away > 0 and crush_away > beans_away:
        return "Crush"
    return "Beans" if beans_away > 0 else "-"


def trailing_percentile(values: pd.Series, window_bars: int) -> pd.Series:
    """0-100: share of the previous window_bars values (bar t itself excluded) that are smaller than the value at t."""
    rank = values.rolling(window_bars + 1, min_periods=window_bars // 2 + 1).rank(method="min")   # 1 = smallest
    count = values.rolling(window_bars + 1, min_periods=window_bars // 2 + 1).count() - 1
    return (rank - 1) / count * 100


def card_context(bars: pd.DataFrame, gap: pd.Series, atr: pd.Series, r: ResearchConfig) -> pd.DataFrame:
    """Per bar, what the terminal card shows next to the gap: 20d = |gap| vs the previous 20 sessions, Vol = |gap| / ATR
    vs the previous 20 sessions (both 0-100, past bars only), their buckets, the entry level and the stop distance."""
    window = r.context_sessions * int(bars.groupby("trading_date").size().median())
    out = pd.DataFrame({"gap": gap, "atr": atr, "entry_level": entry_level(atr, r), "stop_ticks": stop_distance(atr, r),
                        "pct_20d": trailing_percentile(gap.abs(), window),
                        "pct_vol": trailing_percentile(gap.abs() / atr, window)}, index=bars.index)
    out["ratio"] = out["gap"].abs() / out["entry_level"]          # >= 1 = big enough to act on
    out["bucket_20d"] = [bucket(p) for p in out["pct_20d"]]
    out["bucket_vol"] = [bucket(p) for p in out["pct_vol"]]
    return out


def build(cfg: BeanConfig, live: bool = True):
    """Bars, hedge, gap (ticks), z and the trigger table for the development period."""
    r = cfg.research
    bars = load_bars(cfg)
    hedge = crush_hedge(bars, live, r.bar_minutes, r.kalman_drift_per_15_minutes)
    gap = crush_gap(bars, hedge)
    z = gap / adaptive_scale(gap, r.z_half_life_bars)
    session = session_label(bars.index, bars["session_type"])
    half = half_label(bars["trading_date"])
    in_dev = (bars["trading_date"] >= pd.Timestamp(cfg.split.development_start)).values
    rows = []
    for s, side in find_triggers(z.values, bars["session_id"].values, r.trigger_z, r.rearm_z):
        if in_dev[s]:
            rows.append({"bar": s, "time": bars.index[s], "trading_date": bars["trading_date"].iloc[s],
                         "session": session[s], "half": half[s], "side": side,
                         "gap_ticks": gap.iloc[s], "z": z.iloc[s]})
    return bars, hedge, gap, z, pd.DataFrame(rows)


def event_stats(bars: pd.DataFrame, gap: pd.Series, events: list[tuple[int, int]], atr_15: pd.Series,
                weeks: float, dev: np.ndarray) -> dict:
    """Signal statistics of (bar, side) events on these bars. Forward move = ZS close at time + h minus the signal close,
    in the trade's direction (rich -> down), ticks and in units of the 15-min next-hour ATR at the signal."""
    close = bars["ZS_adj_close"]
    atr_at = atr_15.reindex(bars.index, method="ffill").values
    rows = []
    for bar, side in events:
        if not dev[bar] or np.isnan(atr_at[bar]):
            continue
        row = {"half": half_label(bars["trading_date"].iloc[[bar]])[0], "abs_gap": abs(gap.iloc[bar]), "atr": atr_at[bar]}
        for minutes in (30, 60, 120):
            later = close.index.searchsorted(close.index[bar] + pd.Timedelta(minutes=minutes))
            same = later < len(close) and bars["session_id"].iloc[later] == bars["session_id"].iloc[bar]
            row[f"fwd_{minutes}"] = -side * (close.iloc[later] - close.iloc[bar]) / TICK_CENTS if same else np.nan
        adverse, reached, _ = adverse_until_fair_value(bars, gap.values, bar, side)
        row.update(adverse=adverse, reached=reached)
        rows.append(row)
    ev = pd.DataFrame(rows)
    out = {"per_week": len(ev) / weeks, "median_gap": ev["abs_gap"].median(), "reached_fv": ev["reached"].mean(),
           "adverse_per_gap_tick": (ev["adverse"] / ev["abs_gap"]).median()}
    for minutes in (30, 60, 120):
        f = ev[f"fwd_{minutes}"]
        out[f"fwd{minutes}_t"] = f.mean()
        out[f"fwd{minutes}_atr"] = (f / ev["atr"]).mean()
    f60 = (ev["fwd_60"] / ev["atr"]).dropna()
    out["fwd60_tstat"] = f60.mean() / f60.std() * np.sqrt(len(f60))
    out["fwd60_hit"] = (ev["fwd_60"].dropna() > 0).mean()          # of events with a same-session 60-min price
    out["fwd60_flat"] = (ev["fwd_60"].dropna() == 0).mean()
    for half, part in ev.groupby("half"):
        out[f"fwd60_atr_{half}"] = (part["fwd_60"] / part["atr"]).mean()
    out["fwd60_ticks_per_week"] = ev["fwd_60"].sum() / weeks
    return out


def spread_atr_of(gap: pd.Series, hour_bars: int = 4) -> np.ndarray:
    """The spread's risk unit in ZS ticks: the 1-hour range of the gap (this close and hour_bars before), trailing
    28-day mean (spread_backtest, 2026-12-15). Known at each bar's close."""
    hour_range = gap.rolling(hour_bars + 1).max() - gap.rolling(hour_bars + 1).min()
    return hour_range.rolling("28D", min_periods=500).mean().values


def frozen_spread(bars: pd.DataFrame, hedge: pd.DataFrame, entry_bar: int, side: int) -> np.ndarray:
    """Spread P&L in ZS ticks at each close from entry_bar's open on: beans against meal + oil in the hedge known at
    entry (FROZEN: fair value drifting is not P&L, only the legs' prices are). + = the mispricing corrected in prices.
    side +1 = beans rich (short beans, long meal + oil)."""
    e = entry_bar
    bm, bo = hedge["beta_meal"].iloc[e], hedge["beta_oil"].iloc[e]
    move = {leg: np.log(bars[f"{leg}_adj_close"].values[e:]) - np.log(bars[f"{leg}_adj_open"].values[e]) for leg in LEGS}
    return -side * (move["ZS"] - bm * move["ZM"] - bo * move["ZL"]) * bars["ZS_adj_open"].values[e] / TICK_CENTS


@lru_cache(maxsize=2)
def latest_card_values(path: str, data_mtime: float) -> dict:
    """The BASELINE card on the newest bar of a 1-minute ZS / ZM / ZL file (all of it: display only, no test).
    Cached per file version: the file only changes when new data is added."""
    r = load().research
    bars = build_bars(Path(path), r.bar_minutes)
    gap = crush_gap(bars, crush_hedge(bars, True, r.bar_minutes, r.kalman_drift_per_15_minutes))
    atr = next_hour_atr(bars, r)
    # the newest COMPLETE bar (it ends on the minute before a multiple of the bar size): a forming bar has no ATR slot.
    # Need, ATR, percentiles, stop / target distances and the confirmed signal come from it.
    done = ((bars.index + pd.Timedelta(minutes=1)).minute % r.bar_minutes == 0).nonzero()[0][-1]
    card = card_context(bars, gap, atr, r).iloc[done]
    # LIVE: the newest minute (the forming bar's close so far), priced with the hedge known after the last completed
    # bar - the 1-minute gap of intrabar_study. Last / Model / Ticks / Day % / Driver move every minute.
    live = len(bars) - 1
    price = bars["ZS_adj_close"].iloc[live]                # ratio back-adjustment is anchored to the last bar: = actual
    live_gap = gap.iloc[live]
    side = 1 if live_gap > 0 else -1                       # + = beans rich -> short: stop above, target below
    # max(9, round(1.0 ATR)) as tested (grid) and as the ledger trades it; NaN while the ATR warms up (~6 sessions)
    target_ticks = np.maximum(np.round(r.target_atr_multiple * card["atr"]), r.min_gap_ticks)
    position = day_position(bars)[live]
    driver = gap_driver(bars["ZS_adj_close"].values, gap.values, live, side, 60 // r.bar_minutes)
    spread_atr = spread_atr_of(gap, 60 // r.bar_minutes)[done]
    return {"spread_atr": spread_atr, "day_pct": 100 * (position if side > 0 else 1 - position), "driver": driver,
            "price": price, "gap_ticks": live_gap, "closed_gap_ticks": card["gap"], "atr": card["atr"],
            "need": card["entry_level"], "pct_20d": card["pct_20d"], "pct_vol": card["pct_vol"],
            "stop_ticks": card["stop_ticks"], "stop_price": price + side * card["stop_ticks"] * TICK_CENTS,
            "target_ticks": target_ticks, "target_price": price - side * target_ticks * TICK_CENTS,
            "as_of": bars.index[live]}


MONITOR_SHARE = 0.75          # trader, 2026-12-15: amber MONITOR once the live gap is 75% of Need (no confirmed close)


def card_signal(closed_gap: float, live_gap: float, need: float) -> str:
    """SHORT / LONG only on a completed 15-min close >= Need (the tested signal); MONITOR while the live gap is at
    least MONITOR_SHARE of Need but no close has confirmed it; otherwise flat."""
    if abs(closed_gap) >= need:
        return "SHORT" if closed_gap > 0 else "LONG"
    return "MONITOR" if abs(live_gap) >= MONITOR_SHARE * need else "flat"


def bean_cards() -> list[SignalCard]:
    """Terminal producer: the bean crush fair value card (BASELINE 2026-12-14). Live from the NinjaTrader export when
    it exists (LSE has no meal / oil); otherwise the research file, whose old Timestamp shows red on the grid."""
    path = NINJA_FILE if NINJA_FILE.exists() else ROOT / load().data_path
    v = latest_card_values(str(path), path.stat().st_mtime)
    signal = card_signal(v["closed_gap_ticks"], v["gap_ticks"], v["need"])
    return [SignalCard("Beans", "Crush Fair Value", "15m", v["price"], v["price"] - v["gap_ticks"] * TICK_CENTS,
                       v["gap_ticks"] * TICK_CENTS, TICK_CENTS, v["pct_20d"] / 100, signal, f"{v['as_of']:%Y-%m-%d %H:%M}",
                       instrument="ZS front", note="NinjaTrader" if path == NINJA_FILE else "research file",
                       need_ticks=v["need"], vol_context=v["pct_vol"] / 100, day_pct=v["day_pct"], driver=v["driver"],
                       stop_price=v["stop_price"],
                       stop_ticks=v["stop_ticks"], target_price=v["target_price"], target_ticks=v["target_ticks"],
                       spread_stop_ticks=1.5 * v["spread_atr"],
                       extra={"Rules": "entry max(9, 0.5 ATR) | stop max(14, 1.0 ATR) | target 1.0 ATR | no time stop",
                              "Next-hour ATR": f"{v['atr']:.1f} ticks",
                              "Spread ATR": f"{v['spread_atr']:.1f} ticks (the gap's own hourly range)",
                              "Spread-managed": (f"take profit when the spread has made +{abs(v['closed_gap_ticks']):.1f} t (this gap"
                                                 if signal in ("SHORT", "LONG") else "on a signal: take profit when the spread has made back its gap")
                                                + f" in prices; out if it is {1.5 * v['spread_atr']:.1f} t against; beans stop "
                                                  f"stays; no beans target. Watch Spread P&L on the Trade Blotter"})]


TARGETS = ["T1 FV at signal", "T2 80% to FV", "T3 max(9, 0.5 ATR)", "T4 live FV touch"]


def trade(bars: pd.DataFrame, fair: np.ndarray, card: pd.DataFrame, bar: int, side: int, target: str,
          through_ticks: float, cost_ticks: float, stop_slip_ticks: float = 1.0):
    """One vol-unit entry. Signal at bar's close, fill at the next bar's open; side +1 = beans rich = SHORT.
    Stop = card stop distance from the fill (stop order, 1 tick worse; the open if it gapped through). Target = a limit:
    fills at the level when the bar trades through_ticks beyond it (0 = a touch), or at the open if it opened past it.
    Stop before target in the same bar. Otherwise out at the session's last close. Returns (net ticks, exit reason)."""
    o, h, l, c = (bars[f"ZS_adj_{k}"].values for k in ("open", "high", "low", "close"))
    session = bars["session_id"].values
    start = bar + 1
    if start >= len(bars) or session[start] != session[bar]:
        return None
    entry = o[start]
    stop = entry + side * card["stop_ticks"].values[bar] * TICK_CENTS
    gap_c = card["gap"].values[bar] * TICK_CENTS                    # signal close minus fair value, cents
    level = {"T1 FV at signal": fair[bar], "T2 80% to FV": c[bar] - 0.8 * gap_c,
             "T3 max(9, 0.5 ATR)": entry - side * card["entry_level"].values[bar] * TICK_CENTS}.get(target)
    t = start
    while t < len(bars) and session[t] == session[bar]:
        if target == "T4 live FV touch":
            level = fair[t - 1]                                     # the line as known going into this bar
        if (h[t] >= stop) if side > 0 else (l[t] <= stop):         # short: stop above
            fill = max(o[t], stop) if side > 0 else min(o[t], stop)
            return -side * (fill - entry) / TICK_CENTS - cost_ticks - stop_slip_ticks, "stop"
        beyond = through_ticks * TICK_CENTS
        if (l[t] <= level - beyond) if side > 0 else (h[t] >= level + beyond):
            fill = min(o[t], level) if side > 0 else max(o[t], level)
            return -side * (fill - entry) / TICK_CENTS - cost_ticks, "target"
        t += 1
    return -side * (c[t - 1] - entry) / TICK_CENTS - cost_ticks, "session end"


if __name__ == "__main__":
    # self-check on a made-up path: fire, no repeat until re-armed, re-fire, opposite side, session reset
    z = np.array([0.0, 2.0, 2.5, 1.0, 0.5, 1.8, -1.7, -2.0, 1.9, 1.9])
    sid = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 2])
    assert find_triggers(z, sid, 1.645, 0.6745) == [(1, 1), (5, 1), (6, -1), (8, 1), (9, 1)]
    # self-check of the driver (a short): fair value = close - gap x 0.25 c
    flat, up = np.array([100.0, 0, 0, 0, 100.0]), np.array([100.0, 0, 0, 0, 101.0])
    assert gap_driver(flat, np.array([0.0, 0, 0, 0, 12]), 4, 1, 4) == "Crush"        # beans flat, fair value -3 c
    assert gap_driver(up, np.array([0.0, 0, 0, 0, 12]), 4, 1, 4) == "Crush"          # beans +1 c, fair value -2 c: crush did more
    assert gap_driver(up, np.array([0.0, 0, 0, 0, 6]), 4, 1, 4) == "Beans"           # beans +1 c, fair value -0.5 c
    assert gap_driver(flat, np.array([0.0, 0, 0, 0, 12]), 4, -1, 4) == "-"           # a long here: nothing moved its way
    # self-check of the card signal: confirmed close wins; 75% live = MONITOR; below = flat
    assert card_signal(12, 3, 10) == "SHORT" and card_signal(-10, 0, 10) == "LONG"
    assert card_signal(5, -8, 10) == "MONITOR" and card_signal(5, 7, 10) == "flat"
    # self-check of the frozen spread (a short): beans 1000 -> 999 c with meal / oil flat = +4 t; meal +1% with
    # beta_meal 0.5 = +0.5% of 1000 c = +20 t more; the hedge at entry (row 0) is used, not the later row
    toy = pd.DataFrame({f"{leg}_adj_{k}": v for leg, v in [("ZS", [1000.0, 999.0]), ("ZM", [300.0, 303.0]), ("ZL", [50.0, 50.0])]
                        for k in ("open", "close")})
    toy["ZS_adj_close"], toy["ZM_adj_close"] = [999.0, 999.0], [300.0, 303.0]
    toy_hedge = pd.DataFrame({"beta_meal": [0.5, 9.0], "beta_oil": [0.3, 9.0]})
    s = frozen_spread(toy, toy_hedge, 0, 1)
    assert np.isclose(s[0], -np.log(0.999) * 4000) and np.isclose(s[1], s[0] + 0.5 * np.log(1.01) * 4000)

    cfg = load()
    if "stops" in sys.argv[1:]:
        r = cfg.research
        bars, _, gap, z, triggers = build(cfg, live=True)
        atr = next_hour_atr(bars, r)
        # self-check: the ATR at bar i must not change when everything after bar i changes
        i = len(bars) // 2
        altered = bars.copy()
        for column in ["ZS_adj_high", "ZS_adj_low", "ZS_adj_close"]:
            altered.iloc[i + 1:, altered.columns.get_loc(column)] *= 1.5
        assert np.isclose(next_hour_atr(altered, r).iloc[i], atr.iloc[i]), "the ATR looks ahead"

        triggers["atr"] = atr.values[triggers["bar"]]
        triggers["stop_ticks"] = stop_distance(triggers["atr"], r)
        triggers["abs_gap"] = triggers["gap_ticks"].abs()
        triggers = triggers.dropna(subset=["atr"])
        weeks = triggers["trading_date"].nunique() / 5

        def describe(t: pd.DataFrame) -> dict:
            return {"per_week": len(t) / weeks, "stop_median": t["stop_ticks"].median(),
                    "stop_p25": t["stop_ticks"].quantile(.25), "stop_p75": t["stop_ticks"].quantile(.75),
                    "stop_p90": t["stop_ticks"].quantile(.9), "share_at_floor": (r.stop_atr_multiple * t["atr"] <= r.stop_floor_ticks).mean(),
                    "atr_median": t["atr"].median(), "stop_usd_median": t["stop_ticks"].median() * TICK_USD,
                    "gap_median": t["abs_gap"].median(), "stop_over_gap": (t["stop_ticks"] / t["abs_gap"]).median()}

        big = triggers[triggers["abs_gap"] >= r.min_gap_ticks].copy()
        print(f"stop = max({r.stop_atr_multiple} x next-hour ATR, {r.stop_floor_ticks:.0f} ticks); triggers "
              f"{triggers['trading_date'].min():%Y-%m-%d} to {triggers['trading_date'].max():%Y-%m-%d} "
              f"(development, live gap, 15-min baseline); 1 tick = ${TICK_USD} a contract\n")
        print(pd.DataFrame({"all triggers": describe(triggers), f"|gap| >= {r.min_gap_ticks:.0f}": describe(big)}).T
              .round(2).to_string(), "\n")
        print(f"|gap| >= {r.min_gap_ticks:.0f} by session:")
        print(pd.DataFrame({s: describe(t) for s, t in big.groupby("session")}).T.round(2).to_string(), "\n")
        edges = big["abs_gap"].quantile([.25, .5, .75]).values
        big["bucket"] = np.searchsorted(edges, big["abs_gap"].values, side="right") + 1
        print(f"|gap| >= {r.min_gap_ticks:.0f}, gap quartile buckets (edges {np.round(edges, 1).tolist()} ticks):")
        print(pd.DataFrame({f"Q{b}": describe(t) for b, t in big.groupby("bucket")}).T.round(2).to_string(), "\n")
        print(f"|gap| >= {r.min_gap_ticks:.0f} by half:")
        print(pd.DataFrame({h: describe(t) for h, t in big.groupby("half")}).T.round(2).to_string())
        sys.exit()
    # self-check: percentile of the last value vs the ones before it only
    values = pd.Series([1.0, 2, 3, 4, 5, 2.5])
    assert trailing_percentile(values, 5).iloc[-1] == 40.0                     # 1 and 2 of 5 earlier values are smaller
    assert [bucket(p) for p in [50, 75, 85, 95, 99.5]] == [".", "D8", "D9", "D10", "X"]
    # self-check: a short at 100 (stop 4 ticks = 101), target touched at 99 on bar 3 -> +4 ticks - 1 cost
    toy = pd.DataFrame({"ZS_adj_open": [100.0, 100, 99.5, 99.4], "ZS_adj_high": [100.2, 100.5, 99.8, 99.6],
                        "ZS_adj_low": [99.8, 99.6, 99.2, 98.9], "ZS_adj_close": [100.0, 99.6, 99.4, 99.2],
                        "session_id": [1, 1, 1, 1]})
    toy_card = pd.DataFrame({"stop_ticks": [4.0] * 4, "gap": [4.0] * 4, "entry_level": [4.0] * 4})
    assert trade(toy, np.array([99.0] * 4), toy_card, 0, 1, "T1 FV at signal", 0, 1.0) == (3.0, "target")
    if "targets" in sys.argv[1:]:
        r = cfg.research
        bars, _, gap, z, _ = build(cfg, live=True)
        atr = next_hour_atr(bars, r)
        card = card_context(bars, gap, atr, r)
        fair = np.exp(np.log(bars["ZS_adj_close"]) - gap * TICK_CENTS / bars["ZS_adj_close"]).values
        dev = (bars["trading_date"] >= pd.Timestamp(cfg.split.development_start)).values
        weeks = bars.loc[dev, "trading_date"].nunique() / 5
        session = session_label(bars.index, bars["session_type"])
        half = half_label(bars["trading_date"])
        events = [(b, sd) for b, sd in gap_events(gap.values, card["entry_level"].values, bars["session_id"].values,
                                                  r.rearm_share) if dev[b] and not np.isnan(atr.iloc[b])]
        rows = []
        for through in (0.0, 1.0):
            for target in TARGETS:
                for b, sd in events:
                    result = trade(bars, fair, card, b, sd, target, through, r.cost_ticks)
                    if result:
                        rows.append({"through": through, "target": target, "net": result[0], "reason": result[1],
                                     "session": session[b], "half": half[b], "time": bars.index[b], "side": sd})
        res = pd.DataFrame(rows)

        def summary(t: pd.DataFrame) -> dict:
            won, lost = t[t["net"] > 0], t[t["net"] <= 0]
            return {"trades_wk": len(t) / weeks, "net_per_trade_t": t["net"].mean(), "win_rate": len(won) / len(t),
                    "avg_winner_t": won["net"].mean(), "avg_loser_t": lost["net"].mean(),
                    "share_target": (t["reason"] == "target").mean(), "share_stop": (t["reason"] == "stop").mean(),
                    "share_close": (t["reason"] == "session end").mean(), "net_t_wk": t["net"].sum() / weeks,
                    "usd_per_trade": t["net"].mean() * TICK_USD,
                    **{f"net_{h}": g["net"].mean() for h, g in t.groupby("half")}}
        print(f"vol-unit entries, development; fill next open; stop max(14, round(1.0 ATR)) 1 tick worse; "
              f"cost {r.cost_ticks} tick round trip; ticks per contract (1 tick = ${TICK_USD})" + "\n")
        for through in (0.0, 1.0):
            part = res[res["through"] == through]
            label = "TOUCH fills the target" if through == 0 else "target needs 1 tick THROUGH (stricter)"
            print(f"--- {label}")
            print(pd.DataFrame({t: summary(g) for t, g in part.groupby("target", sort=False)}).T.round(2).to_string(), "\n")
        touch = res[res["through"] == 0]
        print("net per trade by session (touch):")
        print(touch.pivot_table(index="target", columns="session", values="net", aggfunc="mean", sort=False).round(2).to_string(), "\n")
        choice = pd.DataFrame({t: summary(g) for t, g in touch.groupby("target", sort=False)}).T
        halves = [c for c in choice.columns if c.startswith("net_2")]
        ok = choice[(choice[halves] > 0).all(axis=1)]
        print("pre-set pick (highest net per trade, positive in both halves, touch):",
              ok["net_per_trade_t"].idxmax() if len(ok) else "none qualifies")
        print("\nthe two chart days (touch):")
        days = touch[touch["time"].dt.strftime("%Y-%m-%d").isin(["2024-11-27", "2024-11-29"])]
        print(days.pivot_table(index="time", columns="target", values="net", sort=False).round(1).to_string())
        sys.exit()
    if "compare" in sys.argv[1:]:
        from dataclasses import replace
        r = cfg.research
        bars, _, gap, z, trig = build(cfg, live=True)
        atr = next_hour_atr(bars, r)
        dev = (bars["trading_date"] >= pd.Timestamp(cfg.split.development_start)).values
        weeks = bars.loc[dev, "trading_date"].nunique() / 5
        z_events = list(zip(trig["bar"], trig["side"]))
        big = [(b, s) for b, s in z_events if abs(gap.iloc[b]) >= r.min_gap_ticks]
        new = gap_events(gap.values, entry_level(atr, r).values, bars["session_id"].values, r.rearm_share)
        old_cfg = replace(cfg, research=replace(r, bar_minutes=5, kalman_drift_per_15_minutes=0.1))
        bars5, _, gap5, _, trig5 = build(old_cfg, live=True)
        dev5 = (bars5["trading_date"] >= pd.Timestamp(cfg.split.development_start)).values
        table = pd.DataFrame({
            "A old 5-min z": event_stats(bars5, gap5, list(zip(trig5["bar"], trig5["side"])), atr, weeks, dev5),
            "B 15-min z": event_stats(bars, gap, z_events, atr, weeks, dev),
            "C 15-min z + gap>=9": event_stats(bars, gap, big, atr, weeks, dev),
            "D NEW gap >= max(9, 0.5 ATR)": event_stats(bars, gap, new, atr, weeks, dev)}).T
        print("signal statistics, development 2021 - Nov 2024, no costs; forward = ZS move in the trade's direction "
              "from the signal close (same session only); ATR = the 15-min next-hour ATR at the signal" + "\n")
        print(table.round(3).T.to_string(), "\n")
        d = table.loc["D NEW gap >= max(9, 0.5 ATR)"]
        halves = [c for c in table.columns if c.startswith("fwd60_atr_")]
        for base in ["A old 5-min z", "B 15-min z"]:
            b = table.loc[base]
            ok_fwd = all(d[h] > b[h] for h in halves)
            ok_adv = d["adverse_per_gap_tick"] < b["adverse_per_gap_tick"]
            print(f"D vs {base}: forward 60 min higher in both halves {ok_fwd}; adverse per gap tick lower {ok_adv} "
                  f"-> {'BETTER' if ok_fwd and ok_adv else 'NOT better on the pre-set rule'}")
        sys.exit()
    if "context" in sys.argv[1:]:
        r = cfg.research
        bars, _, gap, z, _ = build(cfg, live=True)
        atr = next_hour_atr(bars, r)
        card = card_context(bars, gap, atr, r)
        dev = (bars["trading_date"] >= pd.Timestamp(cfg.split.development_start)).values
        events = [b for b, side in gap_events(gap.values, card["entry_level"].values, bars["session_id"].values,
                                               r.rearm_share) if dev[b]]
        at = card.iloc[events].dropna(subset=["pct_20d", "pct_vol"])
        weeks = bars.loc[dev, "trading_date"].nunique() / 5
        order = [".", "D8", "D9", "D10", "X"]
        print(f"At the {len(at)} entries (|gap| >= entry level, development): 20d vs Vol bucket, entries a week")
        table = pd.crosstab(at["bucket_20d"], at["bucket_vol"]).reindex(index=order, columns=order, fill_value=0) / weeks
        print(table.round(2).to_string(), "\n")
        print("percentile medians at entries:", {c: round(at[c].median(), 1) for c in ["pct_20d", "pct_vol"]},
              "| correlation", round(at["pct_20d"].corr(at["pct_vol"]), 2))
        allbars = card[dev].dropna(subset=["pct_vol"])
        print("all bars: share with ratio >= 1 by Vol bucket:",
              allbars.groupby("bucket_vol")["ratio"].apply(lambda x: round((x >= 1).mean(), 2)).reindex(order).to_dict())
        print("\nlast bars (the card):")
        print(card.tail(4)[["gap", "atr", "entry_level", "ratio", "pct_20d", "bucket_20d", "pct_vol", "bucket_vol",
                            "stop_ticks"]].round(1).to_string())
        sys.exit()
    if "vol" in sys.argv[1:]:
        r = cfg.research
        bars, _, gap, z, _ = build(cfg, live=True)
        atr = next_hour_atr(bars, r)
        entry_level = globals()["entry_level"](atr, r).values
        dev = (bars["trading_date"] >= pd.Timestamp(cfg.split.development_start)).values
        session = session_label(bars.index, bars["session_type"])
        rows = []
        for bar, side in gap_events(gap.values, entry_level, bars["session_id"].values, r.rearm_share):
            if dev[bar] and not np.isnan(atr.iloc[bar]):
                adverse, reached, end = adverse_until_fair_value(bars, gap.values, bar, side)
                rows.append({"bar": bar, "session": session[bar], "year": bars["trading_date"].iloc[bar].year,
                             "abs_gap": abs(gap.iloc[bar]), "atr": atr.iloc[bar], "entry_level": entry_level[bar],
                             "adverse": adverse, "reached_fv": reached, "minutes": (end - bar) * r.bar_minutes})
        ev = pd.DataFrame(rows)
        ev["adverse_atr"], ev["floored"] = ev["adverse"] / ev["atr"], ev["entry_level"] <= r.min_gap_ticks
        weeks = bars.loc[dev, "trading_date"].nunique() / 5
        print(f"entry = |gap| >= max({r.entry_atr_multiple} x ATR, {r.min_gap_ticks:.0f} ticks), re-arm inside "
              f"{r.rearm_share} x that; development, 15-min baseline. Adverse = worst ZS move against the trade from the "
              f"signal close until the gap is back at fair value or the session ends.\n")
        print(f"events {len(ev)} ({len(ev) / weeks:.1f} a week); the 9-tick floor set the level on {ev['floored'].mean():.0%}; "
              f"reached fair value {ev['reached_fv'].mean():.0%} (median {ev.loc[ev['reached_fv'], 'minutes'].median():.0f} min); "
              f"median |gap| {ev['abs_gap'].median():.1f} t, ATR {ev['atr'].median():.1f} t\n")
        by = ev.groupby("session").agg(per_week=("bar", lambda x: len(x) / weeks), gap=("abs_gap", "median"),
                                       atr=("atr", "median"), reached_fv=("reached_fv", "mean"))
        print(by.round(2).to_string(), "\n")
        print("adverse move, percentiles: ticks | in ATR | as a multiple of the entry gap")
        q = [.5, .75, .9, .95]
        print(pd.DataFrame({"ticks": ev["adverse"].quantile(q), "ATR": ev["adverse_atr"].quantile(q),
                            "x entry gap": (ev["adverse"] / ev["abs_gap"]).quantile(q)}).round(2).to_string(), "\n")
        print("stop options = max(k x ATR, floor): median stop, stop / entry gap, share of events where price went "
              "through the stop BEFORE fair value (a stop, not a P&L)")
        options = []
        for k in [0.75, 1.0, 1.25, 1.5]:
            for floor in [r.stop_floor_ticks]:
                stop = np.maximum(np.round(k * ev["atr"]), floor)
                options.append({"k_atr": k, "floor": floor, "median_stop_t": stop.median(),
                                "stop_usd": stop.median() * TICK_USD, "stop_over_gap": (stop / ev["abs_gap"]).median(),
                                "stopped_share": (ev["adverse"] >= stop).mean(),
                                "stopped_asia": (ev["adverse"] >= stop)[ev["session"] == "asia"].mean(),
                                "stopped_europe": (ev["adverse"] >= stop)[ev["session"] == "europe"].mean(),
                                "stopped_us": (ev["adverse"] >= stop)[ev["session"] == "us"].mean()})
        print(pd.DataFrame(options).round(2).to_string(index=False))
        sys.exit()
    live = "prior_close" not in sys.argv[1:]
    bars, _, _, _, triggers = build(cfg, live)
    dev = bars[bars["trading_date"] >= pd.Timestamp(cfg.split.development_start)]
    weeks = dev.groupby(half_label(dev["trading_date"]))["trading_date"].nunique() / 5
    per_week = triggers.groupby(["half", "session"]).size().unstack("session").div(weeks, axis=0)
    per_week["all"] = per_week.sum(axis=1)
    print(f"{'live' if live else 'prior-close'} gap, |z| >= {cfg.research.trigger_z}: triggers per week\n",
          per_week.round(1).to_string())
    print("\n|z| at the trigger bar (a meta-model feature):", triggers["z"].abs().describe().round(2).to_dict())
