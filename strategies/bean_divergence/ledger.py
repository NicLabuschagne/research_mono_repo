"""
ledger.py
---------
Forward (paper) ledger of the bean SEMI-SYSTEMATIC BASELINE from LEDGER_START on, on the live NinjaTrader minutes.
The terminal runs update() on every refresh and shows the trades on its Trade Blotter / Performance tabs.

    python -m strategies.bean_divergence.ledger          # self-check, update, print the trades

Append-only event log (forward_ledger/trades.csv): an "opened" row when a signal fires, a "closed" row when that trade
hits its stop or target. Rows are never rewritten. A NinjaTrader restart rebuilds its file from a later start, which can
move the fair value of PAST bars a hair, so only bars after the last checked one (forward_ledger/checked_to.txt) can
open a trade: what was recorded stays recorded.

Rule (README Decisions 2026-12-14), one contract per signal, signals may overlap (as in the development grid):
  signal  first 15-min bar close with |gap| >= max(9, round(0.5 ATR)) on a side; the side re-arms inside half that;
          a new session starts fresh (triggers.gap_events)
  entry   the next bar's open, same session (a signal on a session's last bar is no trade)
Times: signal_time / exit_time are bar labels (a bar's LAST minute, as on the card: 01:14 = the bar 01:00-01:14,
known at 01:15); entry_time is the minute the entry bar opens.
  stop    max(14, round(1.0 ATR)) ticks: the level, or the open if the bar opened through it; 1 tick worse
  target  max(9, round(1.0 ATR)) ticks, touch; stop first when both are in one bar; NO time stop
  cost    1 tick a round trip
The stop / target are kept as TICKS from the entry and replayed on the back-adjusted bars, so a contract roll during a
trade does not move them.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from core_quant.terminal.cards import StrategyDetail, bucket
from strategies.bean_divergence.fair_value import TICK_CENTS, crush_gap, crush_hedge, load
from strategies.bean_divergence.triggers import (NINJA_FILE, TICK_USD, card_context, day_position, frozen_spread,
                                                 gap_driver, gap_events, next_hour_atr, spread_atr_of)
from strategies.crush_strategy.data_ingest import build_bars

LEDGER_START = pd.Timestamp("2026-12-15 00:00", tz="UTC")        # trader, 2026-12-15: forward record starts today
LEDGER_DIR = Path(__file__).parent / "forward_ledger"
LEDGER_FILE, CHECKED_FILE = LEDGER_DIR / "trades.csv", LEDGER_DIR / "checked_to.txt"
NAME = "Beans · Crush Fair Value (Baseline)"
STOP_SLIP_TICKS = 1.0
LOG_COLUMNS = ["event", "signal_time", "side", "gap_t", "atr_t", "need_t", "pct_20d", "pct_vol", "day_pct", "driver", "entry_time",
               "entry_price",
               "stop_t", "stop_price", "target_t", "target_price", "exit_time", "exit_price", "exit_reason", "net_t",
               "recorded_utc", "source"]           # every row has every column, so appended rows always line up
BACKFILL_FROM = pd.Timestamp("2026-12-09 00:00", tz="UTC")       # trader, 2026-12-15: 9-14 Dec added, flagged "backfill"
# development, Jan 2021 - Nov 2024, same rule and fills (python -m strategies.bean_divergence.ledger expected)
EXPECTED = {"per_week": 5.66, "net_t": 0.65, "win_rate": 0.535, "avg_winner_t": 22.96, "avg_loser_t": -25.07}
# SPREAD-MANAGED view (trader, 2026-12-15; spread_exit_study SPREAD-FAIR 1.5, development, NOT significant): same entry,
# out when the frozen-hedge spread has closed the signal's gap in prices (target) or moved 1.5 spread ATR against
# (stop), the card's beans stop kept, no beans target. DISPLAY ONLY: the log above stays the baseline record.
SPREAD_STOP_ATR = 1.5
EXPECTED_SPREAD_NET = 1.16                                       # development, all signals (+1.93 wrong end left out)


def exit_of(o, h, l, start: int, end: int, side: int, stop_ticks: float, target_ticks: float, cost_ticks: float):
    """Replay one trade from the open of bar `start` on bars start..end-1. side +1 = beans rich = SHORT.
    Returns (exit bar, fill price on these bars, "stop" / "target", net ticks), or None while still open."""
    entry = o[start]
    stop = entry + side * stop_ticks * TICK_CENTS
    target = entry - side * target_ticks * TICK_CENTS
    for t in range(start, end):
        if (h[t] >= stop) if side > 0 else (l[t] <= stop):                 # a short is stopped above
            fill = max(o[t], stop) if side > 0 else min(o[t], stop)
            return t, fill, "stop", -side * (fill - entry) / TICK_CENTS - cost_ticks - STOP_SLIP_TICKS
        if (l[t] <= target) if side > 0 else (h[t] >= target):
            fill = min(o[t], target) if side > 0 else max(o[t], target)
            return t, fill, "target", -side * (fill - entry) / TICK_CENTS - cost_ticks
    return None


def managed_exit(o, h, l, c, spread, start, side, stop_t, target_t, spread_target, spread_stop, cost, max_bars=20_000):
    """One beans trade (side +1 = short). spread = spread P&L at each close from `start` (None = the card's beans
    target instead). Spread exits fill at that bar's close; the beans stop is checked first, intrabar (spread_exit_study).
    Returns (mark-to-market steps by bar, net ticks, exit reason, bars held) or None if never closed."""
    entry = prev = o[start]
    stop = entry + side * stop_t * TICK_CENTS
    target = entry - side * target_t * TICK_CENTS
    steps = {}
    for t in range(start, min(start + max_bars, len(o))):
        if (h[t] >= stop) if side > 0 else (l[t] <= stop):              # backstop / card stop, intrabar, first
            fill = max(o[t], stop) if side > 0 else min(o[t], stop)
            steps[t] = -side * (fill - prev) / TICK_CENTS - cost - STOP_SLIP_TICKS
            return steps, sum(steps.values()), "beans stop", t - start + 1
        if spread is None:
            if (l[t] <= target) if side > 0 else (h[t] >= target):
                fill = min(o[t], target) if side > 0 else max(o[t], target)
                steps[t] = -side * (fill - prev) / TICK_CENTS - cost
                return steps, sum(steps.values()), "beans target", t - start + 1
        else:
            s = spread[t - start]
            if s >= spread_target or s <= -spread_stop:
                steps[t] = -side * (c[t] - prev) / TICK_CENTS - cost
                return steps, sum(steps.values()), "spread target" if s > 0 else "spread stop", t - start + 1
        steps[t] = -side * (c[t] - prev) / TICK_CENTS
        prev = c[t]
    return None


def signal_table(bars: pd.DataFrame) -> pd.DataFrame:
    """Gap, ATR and the card's levels per bar (the terminal card's numbers)."""
    r = load().research
    gap = crush_gap(bars, crush_hedge(bars, True, r.bar_minutes, r.kalman_drift_per_15_minutes))
    card = card_context(bars, gap, next_hour_atr(bars, r), r)
    card["target_ticks"] = np.maximum(np.round(r.target_atr_multiple * card["atr"]), r.min_gap_ticks)
    card["day_position"] = day_position(bars)
    close, hour = bars["ZS_adj_close"].values, 60 // r.bar_minutes
    card["driver_short"] = [gap_driver(close, card["gap"].values, b, 1, hour) for b in range(len(bars))]
    card["driver_long"] = [gap_driver(close, card["gap"].values, b, -1, hour) for b in range(len(bars))]
    return card


def read_log() -> pd.DataFrame:
    if not LEDGER_FILE.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.read_csv(LEDGER_FILE, dtype={"signal_time": str})


def append(rows: list[dict]) -> None:
    if rows:
        LEDGER_DIR.mkdir(exist_ok=True)
        pd.DataFrame(rows).reindex(columns=LOG_COLUMNS).to_csv(LEDGER_FILE, mode="a", header=not LEDGER_FILE.exists(),
                                                               index=False)


def update(bars: pd.DataFrame | None = None, now: pd.Timestamp | None = None, backfill: bool = False) -> None:
    """Open trades for new signals, close open trades that hit stop / target. Appends to the log only.
    backfill=True (once): signals from BACKFILL_FROM up to LEDGER_START instead, source "backfill", checked_to untouched."""
    if bars is None:
        if not NINJA_FILE.exists():
            return None
        bars = build_bars(NINJA_FILE, load().research.bar_minutes)
    now = now or pd.Timestamp.now(tz="UTC").floor("s")
    r = load().research
    card = signal_table(bars)
    o, h, l = (bars[f"ZS_adj_{k}"].values for k in ("open", "high", "low"))
    session, times = bars["session_id"].values, bars.index
    checked_to = pd.Timestamp(CHECKED_FILE.read_text().strip()) if CHECKED_FILE.exists() else LEDGER_START
    newest_signal_bar = len(bars) - 2                       # needs the next bar to exist: its open is the entry
    low, high = (BACKFILL_FROM - pd.Timedelta(seconds=1), LEDGER_START) if backfill else (checked_to, times[newest_signal_bar])
    logged = set(zip(read_log()["signal_time"].astype(str), read_log()["side"]))

    rows = []
    for b, side in gap_events(card["gap"].values, card["entry_level"].values, session, r.rearm_share):
        if not (low < times[b] <= high) or np.isnan(card["atr"].iloc[b]) or b + 1 > newest_signal_bar + 1:
            continue
        if (str(times[b]), "short" if side > 0 else "long") in logged:
            continue                                        # already recorded (e.g. a backfill run twice)
        if session[b + 1] != session[b]:
            continue                                        # last bar of a session: no same-session entry
        entry, stop_t, target_t = o[b + 1], card["stop_ticks"].iloc[b], card["target_ticks"].iloc[b]
        rows.append({"event": "opened", "signal_time": str(times[b]), "side": "short" if side > 0 else "long",
                     "gap_t": round(card["gap"].iloc[b], 2), "atr_t": round(card["atr"].iloc[b], 2),
                     "need_t": card["entry_level"].iloc[b], "pct_20d": round(card["pct_20d"].iloc[b], 1),
                     "pct_vol": round(card["pct_vol"].iloc[b], 1),
                     "day_pct": round(100 * (card["day_position"].iloc[b] if side > 0 else 1 - card["day_position"].iloc[b]), 1),
                     "driver": card["driver_short" if side > 0 else "driver_long"].iloc[b], "entry_time": str(times[b + 1] - pd.Timedelta(minutes=r.bar_minutes - 1)),
                     "entry_price": entry,
                     "stop_t": stop_t, "stop_price": entry + side * stop_t * TICK_CENTS, "target_t": target_t,
                     "target_price": entry - side * target_t * TICK_CENTS, "recorded_utc": str(now),
                     "source": "backfill" if backfill else "live"})
    append(rows)
    if not backfill:
        CHECKED_FILE.write_text(str(max(checked_to, times[newest_signal_bar])))

    closes = []
    for trade in open_trades().itertuples():
        if trade.signal_time not in set(map(str, times)):
            continue                                        # older than the loaded history (never for a live trade)
        b = times.get_loc(pd.Timestamp(trade.signal_time))
        side = 1 if trade.side == "short" else -1
        done = exit_of(o, h, l, b + 1, len(bars), side, trade.stop_t, trade.target_t, r.cost_ticks)
        if done:
            t, fill, reason, net = done
            closes.append({"event": "closed", "signal_time": trade.signal_time, "side": trade.side, "exit_time": str(times[t]),
                           "exit_price": trade.entry_price + (fill - o[b + 1]), "exit_reason": reason,
                           "net_t": round(net, 2), "recorded_utc": str(now), "source": trade.source})
    append(closes)
    return bars


def spread_view(bars: pd.DataFrame, table: pd.DataFrame) -> dict:
    """Per trade (signal_time): the SPREAD-MANAGED view - spread P&L now (frozen hedge), its target / stop in ticks,
    and where the spread rule exits (or "open"). Recomputed from the bars on every refresh (display only)."""
    if bars is None or table.empty:
        return {}
    r = load().research
    card = signal_table(bars)
    hedge = crush_hedge(bars, True, r.bar_minutes, r.kalman_drift_per_15_minutes)
    satr = spread_atr_of(card["gap"], 60 // r.bar_minutes)
    o, h, l, c = (bars[f"ZS_adj_{k}"].values for k in ("open", "high", "low", "close"))
    times, out = bars.index, {}
    for t in table.itertuples():
        stamp = pd.Timestamp(t.signal_time)
        if stamp not in times or np.isnan(satr[times.get_loc(stamp)]):
            continue
        b = times.get_loc(stamp)
        side = 1 if t.side == "short" else -1
        if b + 1 >= len(bars):
            continue
        spread = frozen_spread(bars, hedge, b + 1, side)
        target, stop = t.gap_t * side, SPREAD_STOP_ATR * satr[b]
        done = managed_exit(o, h, l, c, spread, b + 1, side, t.stop_t, 0, target, stop, r.cost_ticks)
        if done:
            _, net, why, held = done
            out[t.signal_time] = {"spread": spread[held - 1], "target": target, "stop": stop,
                                  "exit": f"{why} {net:+.1f} t", "net": net, "exit_time": str(times[b + held])}
        else:
            out[t.signal_time] = {"spread": spread[-1], "target": target, "stop": stop, "exit": "open", "net": None}
    return out


def trades() -> pd.DataFrame:
    """One row per trade: the opened row, with the closed row's exit columns when it has one."""
    log = read_log()
    if log.empty:
        return pd.DataFrame()
    opened = log[log["event"] == "opened"].drop(columns=[c for c in ("exit_time", "exit_price", "exit_reason", "net_t")
                                                          if c in log.columns])
    closed = log.loc[log["event"] == "closed", ["signal_time", "side", "exit_time", "exit_price", "exit_reason", "net_t"]]
    table = opened.merge(closed, on=["signal_time", "side"], how="left")
    table["status"] = np.where(table["exit_reason"].notna(), "closed", "open")
    return table.sort_values("signal_time").reset_index(drop=True)


def open_trades() -> pd.DataFrame:
    table = trades()
    return table[table["status"] == "open"] if not table.empty else table


def pct(value: float) -> str:
    return "-" if pd.isna(value) else f"{value:.0f} {bucket(value)}"


def spread_cells(v: dict | None) -> list:
    """The blotter's four spread-managed cells for one trade ("-" when the bars no longer cover it)."""
    if v is None:
        return [None, "-", "-", "-"]
    return [round(v["spread"], 1), f"+{v['target']:.1f}", f"-{v['stop']:.1f}", v["exit"]]


def bean_details() -> list[StrategyDetail]:
    """Terminal producer (Trade Blotter / Performance): updates the ledger, then shows it. Net in TICKS."""
    bars = update()
    table = trades()
    view = spread_view(bars, table)
    columns = ["Signal (UTC)", "Side", "Gap (t)", "Need", "20d %ile", "Vol %ile", "Day %", "Driver", "Entry (UTC)", "Entry Px", "Stop Px",
               "Target Px", "Exit (UTC)", "Exit Reason", "Net (t)", "Net $", "Spread P&L (t)", "Spr Target", "Spr Stop",
               "Spread Exit", "Source"]
    rows = [] if table.empty else [
        [t.signal_time[:16], t.side.upper(), t.gap_t, t.need_t, pct(t.pct_20d), pct(t.pct_vol), round(t.day_pct), t.driver, t.entry_time[:16],
         t.entry_price, t.stop_price, t.target_price, t.exit_time[:16] if isinstance(t.exit_time, str) else "OPEN",
         t.exit_reason if isinstance(t.exit_reason, str) else "", t.net_t, t.net_t * TICK_USD if pd.notna(t.net_t) else None,
         *spread_cells(view.get(t.signal_time)),
         t.source.capitalize()]
        for t in table[::-1].itertuples()]
    spread_net = pd.Series([v["net"] for v in view.values() if v["net"] is not None], dtype=float)
    closed = table[table["status"] == "closed"].sort_values("exit_time") if not table.empty else table
    net = closed["net_t"] if not closed.empty else pd.Series(dtype=float)
    first = pd.Timestamp(table["signal_time"].min()) if not table.empty else LEDGER_START   # backfill counts too
    weeks = max((pd.Timestamp.now(tz="UTC") - first).days / 7, 1 / 7)
    sheet = [("Closed Trades", len(net), "-"), ("Open Trades", len(table) - len(net), "-"),
             ("Trades per Week", len(table) / weeks if len(table) else None, EXPECTED["per_week"]),
             ("Net per Trade (t)", net.mean() if len(net) else None, EXPECTED["net_t"]),
             ("Win Rate", (net > 0).mean() if len(net) else None, EXPECTED["win_rate"]),
             ("Average Winner (t)", net[net > 0].mean() if (net > 0).any() else None, EXPECTED["avg_winner_t"]),
             ("Average Loser (t)", net[net < 0].mean() if (net < 0).any() else None, EXPECTED["avg_loser_t"]),
             ("Net Total (t)", net.sum(), "-"), ("Net Total $ (1 contract)", net.sum() * TICK_USD, "-"),
             ("Spread-managed Closed", len(spread_net), "-"),
             ("Spread-managed Net per Trade (t)", spread_net.mean() if len(spread_net) else None, EXPECTED_SPREAD_NET)]
    return [StrategyDetail(NAME, columns, rows, sheet, list(net.cumsum()),
                           closed=list(zip(closed["exit_time"], net)) if len(net) else [], unit="t")]


if __name__ == "__main__":
    import sys
    # self-check: a short at 100 (stop 4 ticks = 101, target 4 ticks = 99). Bar 1 touches 99 -> +4 - 1 cost.
    o, h, l = np.array([100.0, 99.8, 99.5]), np.array([100.2, 100.0, 99.9]), np.array([99.9, 98.9, 99.0])
    assert exit_of(o, h, l, 0, 3, 1, 4, 4, 1.0) == (1, 99.0, "target", 3.0)
    # a long at 100 that opens through its stop (99) at 98.5: filled at the open, -6 ticks - 1 cost - 1 slip
    o2, h2, l2 = np.array([100.0, 98.5]), np.array([100.1, 99.0]), np.array([99.6, 98.0])
    assert exit_of(o2, h2, l2, 0, 2, -1, 4, 4, 1.0) == (1, 98.5, "stop", -8.0)
    assert exit_of(o, h, l, 0, 1, 1, 4, 4, 1.0) is None                     # nothing hit yet: still open
    print("ledger self-check OK")
    if "expected" in sys.argv[1:]:
        # the development numbers behind EXPECTED, on the research file (no ledger write)
        from strategies.bean_divergence.triggers import build
        cfg = load(); r = cfg.research
        bars, _, gap, _, _ = build(cfg, live=True)
        card = signal_table(bars)
        oo, hh, ll = (bars[f"ZS_adj_{k}"].values for k in ("open", "high", "low"))
        sid, dev = bars["session_id"].values, (bars["trading_date"] >= pd.Timestamp(cfg.split.development_start)).values
        nets = []
        for b, side in gap_events(card["gap"].values, card["entry_level"].values, sid, r.rearm_share):
            if dev[b] and not np.isnan(card["atr"].iloc[b]) and b + 1 < len(bars) and sid[b + 1] == sid[b]:
                done = exit_of(oo, hh, ll, b + 1, len(bars), side, card["stop_ticks"].iloc[b], card["target_ticks"].iloc[b], r.cost_ticks)
                nets.append(done[3] if done else np.nan)
        net = pd.Series(nets).dropna()
        weeks = bars.loc[dev, "trading_date"].nunique() / 5
        print(f"development: {len(net)} trades, {len(net) / weeks:.2f} a week, net {net.mean():+.2f} t, win {(net > 0).mean():.1%}, "
              f"avg winner {net[net > 0].mean():+.2f} t, avg loser {net[net < 0].mean():+.2f} t")
        sys.exit()
    update(backfill="backfill" in sys.argv[1:])
    print(trades().to_string() if not trades().empty else "no trades yet")
