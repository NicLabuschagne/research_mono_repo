"""
cards.py
--------
Wheat-corn as signal cards (and History / Tear sheet / My log data) for the terminal preview. Uses the engine's
state.json (written by the dashboard / engine) for signals and positions, and recomputes only the gap history from the
live bar files for the context. Fetches nothing; the only write is log_action (the user's own log, the same file and
record as the old dashboard's "l" key).

  fast  = the anchored fair value (memory 1.5 sessions)       context: |gap| vs the previous 20 sessions
  slow  = the locked rule's K20 Kalman fair value              context: |gap| vs the previous 20 sessions
  ATR   = the next-hour, time-of-day ATR (the bean card's, on ZW): DISPLAY ONLY, the rule does not use it
          Need = the gap at z = entry z (the rule's own entry level), Ratio = |gap| / Need = |z| / entry z,
          Vol %ile = |gap| / ATR vs the previous 20 sessions (2026-12-14 look: ATR filters / stops / targets do not
          suit wheat, so they are information only)
  beans = price only (LSE has no meal / oil, so no crush fair value live)
"""
import io
import json
from contextlib import redirect_stdout
from dataclasses import replace

import numpy as np
import pandas as pd

from core_quant.terminal.cards import SignalCard, StrategyDetail, gap_context
from strategies.bean_divergence.triggers import time_of_day_profile
from strategies.wheat_corn_lag.anchored_rule import anchored_gap
from strategies.wheat_corn_lag.forward import LEGS
from strategies.wheat_corn_lag.kalman_rule import TICK_CENTS, make_kalman_evaluator
from strategies.wheat_corn_lag.live.engine import ACTIONS_FILE, CONTEXT_BARS, STATE_FILE, now_utc
from strategies.wheat_corn_lag.strategy import load

ANCHORED, LOCKED = "Wheat/Corn RV · Anchored", "Wheat/Corn RV · Kalman K20 (Locked)"
WORKING = "Wheat/Corn RV · Anchored, Working (Shadow)"


def working_word(a: dict) -> str:
    """The shadow working rule now: lots it holds and what it says at the last close."""
    open_ = [r for r in a.get("working", {}).get("positions", []) if r["status"] == "open"]
    if not open_:
        return "flat"
    return " · ".join(f"{r['side']} {r['lots_now']} lot{'s' if r['lots_now'] != 1 else ''}"
                      + (f" -> {r['action_now'].upper()} at next open" if r["action_now"] else "") for r in open_)


def next_hour_atr_c(bars: pd.DataFrame, profile_sessions: int = 12, regime_hours: int = 16) -> pd.Series:
    """Expected range (cents) of ZW in the hour after each 15-min bar, known at its close: the normal range of that
    hour at this time of day (EWMA over previous days) x how busy the market has been vs normal (the bean card's ATR)."""
    hour = 4
    high, low, before = bars["W_high"].rolling(hour).max(), bars["W_low"].rolling(hour).min(), bars["W"].shift(hour)
    hourly = np.maximum(high, before) - np.minimum(low, before)
    regime = (hourly / time_of_day_profile(hourly, profile_sessions)).ewm(span=regime_hours * hour, min_periods=hour).mean()
    return time_of_day_profile(hourly.shift(-hour), profile_sessions) * regime


def gap_histories() -> dict:
    """The fast and slow gap in cents on every live bar (the same functions the engine uses), and the ATR (cents)."""
    cfg = load()
    live_cfg = replace(cfg, **{field: live_file for field, (_, live_file) in LEGS.items()})
    with redirect_stdout(io.StringIO()):
        _, _, bars, features = make_kalman_evaluator(live_cfg, include_holdout=True)
    price = bars["W"]
    fast = price - price * np.exp(-anchored_gap(bars, cfg.anchored_rule))
    slow = features[f"kgap_{cfg.kalman_rule.memory_sessions}s"] * price
    return {"fast": fast, "slow": slow, "atr": next_hour_atr_c(bars)}


def holding_word(sides: list[str], no_signal_word: str) -> str:
    """With no new signal, an open position wins the headline: "holding LONG", "holding SHORT x2"."""
    if not sides:
        return no_signal_word
    words = []
    for side in ["long", "short"]:
        count = sides.count(side)
        if count:
            words.append(side.upper() + (f" x{count}" if count > 1 else ""))
    return "holding " + " + ".join(words)


def anchored_signal_word(a: dict) -> str:
    if a["tradable"] and a["z"] is not None and abs(a["z"]) >= a["entry_z"]:
        return "LONG" if a["z"] > 0 else "SHORT"                # z + = wheat cheap -> long
    no_signal = "flat" if a["tradable"] and a["z"] is not None else "not tradable"
    return holding_word([p["side"] for p in a["positions"]], no_signal)


def locked_signal_word(locked: dict) -> str:
    s = locked["signal_s"]
    if s is not None and (s >= locked["long_above"] or s <= locked["short_below"]):
        return "LONG" if s >= locked["long_above"] else "SHORT"
    open_sides = [r["side"] for r in locked["history"] if r["exit_reason"] == "open"]
    return holding_word(open_sides, "flat" if s is not None else "not tradable")


def wheat_cards(state: dict | None = None, histories: dict | None = None) -> list[SignalCard]:
    state = state or json.loads(STATE_FILE.read_text())
    histories = histories if histories is not None else gap_histories()
    a, locked, beans, corn = state["anchored"], state["locked"], state.get("beans", {}), state.get("corn", {})
    as_of = state["last_bar_end_utc"][:16]
    perf = a["performance"]
    atr = histories["atr"].dropna()
    atr_now = float(atr.iloc[-1]) if len(atr) else None
    # the gap at z = entry z: z is the gap over its 20-session scale, so |gap / z| x entry z
    need = abs(a["gap_c"] / a["z"]) * a["entry_z"] / TICK_CENTS if a["z"] and a["gap_c"] is not None else None
    fast = SignalCard(
        "Wheat", ANCHORED, "fast", a["wheat"], a["fair_value"], a["gap_c"], TICK_CENTS,
        gap_context(histories["fast"], CONTEXT_BARS), anchored_signal_word(a), as_of, instrument="ZW front",
        note=f"z {a['z']:+.2f}" if a["z"] is not None else "z n/a (roll / warm-up)",
        extra={"Open Positions": len(a["positions"]), "Working Rule (Shadow)": working_word(a),
               "Forward Performance": f"{perf['trades']} closed, {perf.get('net_per_trade_c', float('nan')):+.2f} c net per trade "
                          f"(expected {a['expected']['net_per_trade_c']:+.2f})",
               "Next-Hour ATR": f"{atr_now:.2f} c ({atr_now / TICK_CENTS:.0f} ticks); gap = {abs(a['gap_c']) / atr_now:.1f} ATR"
                               if atr_now and a["gap_c"] is not None else "n/a",
               "Need / Ratio": f"gap at z {a['entry_z']:.1f}; Ratio = |z| / {a['entry_z']:.1f} (display: rule unchanged)"},
        need_ticks=need, vol_context=gap_context(histories["fast"] / histories["atr"], CONTEXT_BARS))
    slow_gap = locked["gap_c"]
    slow = SignalCard(
        "Wheat", LOCKED, "slow", a["wheat"], a["wheat"] - slow_gap if slow_gap is not None else None, slow_gap,
        TICK_CENTS, gap_context(histories["slow"], CONTEXT_BARS), locked_signal_word(locked), as_of, instrument="ZW front",
        note=f"s {locked['signal_s']:+.2f}" if locked["signal_s"] is not None else "s n/a (roll / warm-up)",
        extra={"Open Positions": locked["open"],
               "Forward Performance": f"{locked['trades']} closed, {(locked['net_per_trade_c'] or float('nan')):+.2f} c net per trade"})
    bean = SignalCard("Beans", "Live Price (LSE)", "-", beans.get("price"), None, None, 0.25, None, "no model",
                      (beans.get("bar_utc") or "")[:16].replace("T", " "), instrument="ZS front",
                      note="Price only: no meal/oil")
    corn_card = SignalCard("Corn", "Corn Fair Value", "fast", corn.get("price"), None, None, 0.25, None, "no model",
                           (corn.get("bar_utc") or "")[:16].replace("T", " "), instrument="ZC front",
                           note="Price only: CORN.F (LSE)")
    return [fast, slow, bean, corn_card]


def wheat_details(state: dict | None = None) -> list[StrategyDetail]:
    """History, tear sheet and equity of both rules, as the old dashboard shows them."""
    state = state or json.loads(STATE_FILE.read_text())
    a, locked = state["anchored"], state["locked"]
    perf, expected = a["performance"], a["expected"]
    anchored = StrategyDetail(
        ANCHORED,
        ["Entry (UTC)", "Side", "Entry #", "Z-Score", "Gap %ile", "Entry Px", "Exit (UTC)", "Exit Reason", "Net (c)", "MFE (c)",
         "MAE (c)", "Position MAE (c)", "Slow Model"],
        [[r["entry_time"][:16], r["side"].upper(), r["entry_number"], r["z_at_signal"], r.get("ctx"), r["entry_price"],
          r["exit_time"][:16], r["exit_reason"], r["net_c"], r.get("mfe_c"), r.get("mae_c"), r.get("position_mae_c"),
          "Agrees" if r["slow_agrees"] else "Disagrees"] for r in a["history"]],
        [("Closed Trades", perf["trades"], "-"), ("Trades per Week", perf["per_week"], expected["per_week"]),
         ("Net per Trade (c)", perf.get("net_per_trade_c"), expected["net_per_trade_c"]),
         ("Win Rate", perf.get("hit_rate"), expected["hit_rate"]),
         ("Average Winner (c)", perf.get("avg_winner_c"), expected["avg_winner_c"]),
         ("Average Loser (c)", perf.get("avg_loser_c"), expected["avg_loser_c"]),
         ("Exits at Fair Value", perf.get("share_fair_value"), expected["share_fair_value"]),
         ("Net Total (c)", perf["net_c_total"], "-"), ("Max Drawdown (c)", perf["max_dd_c"], "-170 (5y development worst)")],
        perf["equity"], str(STATE_FILE.parent / "equity.png"))
    closed = sorted((r for r in locked["history"] if r["exit_time"]), key=lambda r: r["exit_time"])
    locked_detail = StrategyDetail(
        LOCKED,
        ["Entry (UTC)", "Side", "Entry Px", "Exit (UTC)", "Exit Reason", "Net (c)"],
        [[r["entry_time"][:16], r["side"].upper(), r["entry_price"], r["exit_time"][:16], r["exit_reason"], r["net_c"]]
         for r in sorted(locked["history"], key=lambda r: r["entry_time"], reverse=True)],
        [("Closed Trades", locked["trades"], "-"), ("Open Positions", locked["open"], "-"),
         ("Net per Trade (c)", locked["net_per_trade_c"], "-"), ("Net Total (c)", locked["net_c_total"], "-")],
        list(np.cumsum([r["net_c"] for r in closed])))
    rows = a.get("working", {}).get("positions", [])
    closed_rows = sorted((r for r in rows if r["status"] == "closed"), key=lambda r: r["start"])
    worst = lambda key: min((r[key] for r in closed_rows), default=None)
    working = StrategyDetail(
        WORKING,
        ["Start (UTC)", "Side", "Entries", "Status", "Held Net (c)", "Worked Net (c)", "Held MAE (c)", "Worked MAE (c)", "Fills",
         "Current"],
        [[r["start"][:16], r["side"].upper(), r["entries"], r["status"].capitalize(), r["hold_net_c"], r["work_net_c"], r["hold_mae_c"],
          r["work_mae_c"], r["trips"], (f"{r['lots_now']} lots" + (f", {r['action_now']}" if r["action_now"] else "")) if r["status"] == "open" else ""]
         for r in rows],
        [("Rule", a.get("working", {}).get("rule", "-"), "-"), ("Closed Positions", len(closed_rows), "-"),
         ("Held Net Total (c)", sum(r["hold_net_c"] for r in closed_rows), "-"),
         ("Worked Net Total (c)", sum(r["work_net_c"] for r in closed_rows), "-"),
         ("Held Worst MAE (c)", worst("hold_mae_c"), "-"), ("Worked Worst MAE (c)", worst("work_mae_c"), "-"),
         ("Sharpe (Development)", 1.71, "1.56 (held)")],
        list(np.cumsum([r["work_net_c"] for r in closed_rows])))
    return [anchored, locked_detail, working]


# ---- my log: the same file and record as the old dashboard's "l" key, so both screens share one log
def my_log() -> list[list]:
    if not ACTIONS_FILE.exists():
        return []
    records = [json.loads(line) for line in ACTIONS_FILE.read_text().splitlines() if line.strip()]
    return [[r["time"][:16], r["wheat"], r["z"], r["open_positions"], r["text"]] for r in reversed(records)]


def log_action(text: str) -> None:
    a = json.loads(STATE_FILE.read_text())["anchored"]
    record = {"time": str(now_utc().floor("s")), "wheat": a["wheat"], "z": a["z"],
              "open_positions": len(a["positions"]), "text": text}
    with ACTIONS_FILE.open("a") as file:
        file.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    for card in wheat_cards():
        print(card.market, card.strategy, card.line, card.fair_value, card.gap, card.gap_ticks, card.context, card.signal)
