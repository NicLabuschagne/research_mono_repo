"""
engine.py
---------
The live engine behind the dashboard: pull new bars, re-run the rules, write the state the screen shows.

    python -m strategies.wheat_corn_lag.live.engine              # pull from LSE, recompute, write state.json
    python -m strategies.wheat_corn_lag.live.engine --no-fetch   # recompute on the bars already on disk
    python -m strategies.wheat_corn_lag.live.engine --check      # self-check: live files give the validated trades

Each update
  1. pulls new 15-minute bars into data/raw/*_live.parquet (forward.fetch: the API must match the file, and the
     last 15 days are re-read because the vendor revises recent bars by 1-3 ticks for up to ~8 sessions);
  2. re-runs BOTH rules from scratch on all bars (never appends signals: a revised bar can change them);
  3. writes runs/live/state.json (what the screen shows) and appends what changed to runs/live/events.jsonl.
Paper only: nothing here sends an order.

Rules shown
  anchored  the working version (config anchored_rule: memory 1.5, z 1.0 / 1.5 / 2.0 entries, max 3 open, exit at
            fair value or after 2 sessions). Forward results count from FORWARD_START.
  locked    the locked Kalman rule (config kalman_rule), shown alongside like forward.py.
"""
import io
import json
import sys
from contextlib import redirect_stdout
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core_quant.terminal.cards import context_path, excursions_c, gap_context, position_excursions
from strategies.wheat_corn_lag.anchored_rule import (anchored_book, anchored_gap, anchored_signal,
                                                     make_anchored_evaluator, slow_signal)
from strategies.wheat_corn_lag.features import BARS_PER_SESSION
from strategies.wheat_corn_lag.forward import LEGS, fetch
from strategies.wheat_corn_lag.kalman_rule import TICK_CENTS, cents_row, kalman_signal, make_kalman_evaluator
from strategies.wheat_corn_lag.live.working import SHADOW, SHADOW_NAME, work
from strategies.wheat_corn_lag.strategy import STRATEGY_DIR, load, wheat_first_notice_days

LIVE_DIR = STRATEGY_DIR / "runs" / "live"
STATE_FILE, EVENTS_FILE, ACTIONS_FILE = LIVE_DIR / "state.json", LIVE_DIR / "events.jsonl", LIVE_DIR / "my_actions.jsonl"
FORWARD_START = pd.Timestamp("2026-11-03", tz="UTC")       # the day after the locked rule's lock
CONTEXT_BARS = 20 * BARS_PER_SESSION                       # ctx = |gap| percentile vs the previous 20 sessions
# what the walk-forward led us to expect (runs/20261117-114551_validation, walk-forward picks 2021-2025)
EXPECTED = {"net_per_trade_c": 3.13, "hit_rate": 0.68, "per_week": 1.64, "share_fair_value": 0.74,
            "avg_winner_c": 9.35, "avg_loser_c": -9.90}


def now_utc() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def anchored_state(cfg, bars, features) -> dict:
    """Market, signal, open positions and forward results of the anchored rule at the last finished bar."""
    rule = cfg.anchored_rule
    cost = rule.cost_ticks * TICK_CENTS
    tradable = kalman_signal(features, cfg.kalman_rule).notna()
    gap = anchored_gap(bars, rule)
    z = anchored_signal(gap, rule, tradable)
    slow = slow_signal(cfg, features)
    trades = anchored_book(bars, z, rule, slow)
    last = len(bars) - 1
    price = bars["W"].values
    fair = price * np.exp(-gap.values)

    # a trade whose "exit" is only the end of the data is still open ("roll" = the loop ran out of bars);
    # "fair value" on the last bar = price closed back at fair value: the exit fills at the next bar's open
    at_end = trades["exit_bar"] == last
    trades["status"] = np.where(at_end & (trades["exit_reason"] == "roll"), "open",
                                np.where(at_end & (trades["exit_reason"] == "fair value"), "exit at next open", "closed"))
    trades["entry_time"] = bars.index[trades["entry_bar"].values]
    trades["entry_price"] = bars["W_open"].values[trades["entry_bar"].values]
    trades["z_at_signal"] = z.values[trades["entry_bar"].values - 1]
    trades["net_c"] = trades["move_c"] - cost

    positions = []
    for trade in trades[trades["status"] != "closed"].itertuples():
        bars_left = rule.stop_sessions * BARS_PER_SESSION - (last - trade.entry_bar)
        positions.append({"entry_time": str(trade.entry_time), "side": "long" if trade.side > 0 else "short",
                          "entry_number": int(trade.rung), "z_at_signal": float(trade.z_at_signal),
                          "entry_price": float(trade.entry_price), "now_c": float(trade.side * (price[last] - trade.entry_price)),
                          "to_fair_value_c": float(trade.side * (fair[last] - price[last])),
                          "time_stop_in_sessions": float(bars_left / BARS_PER_SESSION),
                          "slow_agrees": not bool(trade.disagree), "status": trade.status})

    # the next add for each side that has open trades: the deepest z entered + add_step
    next_adds = {}
    for side, name in [(1, "long"), (-1, "short")]:
        open_side = trades[(trades["status"] != "closed") & (trades["side"] == side)]
        if len(open_side) and len(open_side) < rule.max_open:
            next_adds[name] = float(side * (np.abs(open_side["z_at_signal"]).max() + rule.add_step))

    forward = trades[(trades["status"] == "closed") & (trades["exit_time"] >= FORWARD_START)].sort_values("exit_time")
    weeks = max((now_utc() - FORWARD_START).days / 7, 1 / 7)
    net = forward["net_c"]
    equity = net.cumsum()
    performance = {"trades": int(len(forward)), "per_week": len(forward) / weeks,
                   "net_c_total": float(net.sum()), "max_dd_c": float((equity - np.maximum(equity.cummax(), 0)).min()) if len(net) else 0.0,
                   "share_fair_value": float((forward["exit_reason"] == "fair value").mean()) if len(net) else np.nan,
                   "equity": [float(value) for value in equity.values]}
    if len(net):
        performance.update({key: float(value) for key, value in cents_row(forward, cost).items() if key != "trades"})

    history = trades[trades["exit_time"] >= FORWARD_START].sort_values("entry_time", ascending=False)
    gap_c = pd.Series(price - fair, index=bars.index)     # the card's fast gap, signed cents
    high, low = bars["W_high"].values, bars["W_low"].values
    # whole-position heat: overlapping same-side entries summed (1 contract each), shown on every entry of the position
    stacks = position_excursions(trades["entry_bar"].values, trades["exit_bar"].values, trades["side"].values,
                                    trades["entry_price"].values, high, low)
    trades["position_mae_c"] = stacks["mae_c"].values[stacks.attrs["position_of"]]
    history = history.assign(position_mae_c=trades.loc[history.index, "position_mae_c"])
    trades["position"] = stacks.attrs["position_of"]
    working = working_shadow(trades, bars, gap_c, cost)
    at_signal, excursion = {}, {}
    for t in history.itertuples():
        # the decision bar is the one BEFORE the entry bar (the entry fills at the entry bar's open)
        at_signal[t.Index] = (gap_context(gap_c.iloc[:t.entry_bar], CONTEXT_BARS), float(gap_c.iloc[t.entry_bar - 1]))
        # held from the entry bar's open through the exit bar (a fair-value exit fills at the NEXT bar's open)
        excursion[t.Index] = excursions_c(high[t.entry_bar:t.exit_bar + 1], low[t.entry_bar:t.exit_bar + 1], t.entry_price, t.side)
    history_rows = [{"entry_time": str(t.entry_time), "side": "long" if t.side > 0 else "short", "entry_number": int(t.rung),
                     "z_at_signal": float(t.z_at_signal), "entry_price": float(t.entry_price),
                     "exit_time": "" if t.status != "closed" else str(t.exit_time), "exit_reason": t.exit_reason if t.status == "closed" else t.status,
                     "exit_price": float(t.entry_price + t.side * t.move_c) if t.status == "closed" else None,
                     "net_c": float(t.net_c), "slow_agrees": not bool(t.disagree),
                     "ctx": at_signal[t.Index][0], "gap_c": round(at_signal[t.Index][1], 2),
                     "mfe_c": excursion[t.Index][0], "mae_c": excursion[t.Index][1],
                     "position_mae_c": float(t.position_mae_c)} for t in history.itertuples()]

    fnds = wheat_first_notice_days(bars.index[-1].year, bars.index[-1].year + 1)
    next_fnd = fnds[fnds >= bars.index[-1].normalize()][0]
    slow_now = slow.iloc[-1]
    return {"wheat": float(price[last]), "corn": float(bars["C"].iloc[-1]), "fair_value": float(fair[last]),
            "gap_c": float(price[last] - fair[last]), "z": float(z.iloc[-1]), "z_before": float(z.iloc[-2]),
            "tradable": bool(tradable.iloc[-1]), "entry_z": rule.entry_z, "add_step": rule.add_step, "max_open": rule.max_open,
            "slow_gap_c": float(-slow_now * price[last]) if pd.notna(slow_now) else np.nan,
            "slow_agrees": bool(np.sign(slow_now) == np.sign(z.iloc[-1])) if pd.notna(slow_now) and pd.notna(z.iloc[-1]) else None,
            "next_roll_window_from": str((next_fnd - pd.offsets.BDay(cfg.roll_business_days_before_fnd)).date()),
            "positions": positions, "next_adds": next_adds, "performance": performance, "history": history_rows,
            "expected": EXPECTED, "working": working}


def working_shadow(trades: pd.DataFrame, bars: pd.DataFrame, gap_c: pd.Series, cost: float) -> dict:
    """The candidate execution rule (live/working.py SHADOW) run on every forward anchored position, next to holding
    it. Shadow only: nothing here changes the signal, the positions or the ledger."""
    ctx = context_path(gap_c, CONTEXT_BARS, FORWARD_START - pd.Timedelta(days=7)).reindex(bars.index).values
    open_, high, low = bars["W_open"].values, bars["W_high"].values, bars["W_low"].values
    forward = trades.loc[trades["exit_time"] >= FORWARD_START, "position"].unique()
    rows = []
    for _, members in trades[trades["position"].isin(forward)].groupby("position"):
        is_open = bool((members["status"] != "closed").any())
        held = work(members, open_, high, low, ctx, cost, None, None)
        worked = work(members, open_, high, low, ctx, cost, **SHADOW, decide_last=is_open)
        last = int(members["exit_bar"].max())
        rows.append({"start": str(bars.index[int(members["entry_bar"].min())]), "side": "long" if members["side"].iloc[0] > 0 else "short",
                     "entries": len(members), "status": "open" if is_open else "closed",
                     "end": "" if is_open else str(bars.index[last]),
                     "hold_net_c": float(held["net_c"]), "work_net_c": float(worked["net_c"]),
                     "hold_mae_c": float(held["mae_c"]), "work_mae_c": float(worked["mae_c"]), "trips": int(worked["trips"]),
                     "lots_now": int(worked["lots_now"]) if is_open else 0, "action_now": worked["action_now"],
                     "ctx_now": None if np.isnan(ctx[last]) else float(ctx[last])})
    return {"rule": SHADOW_NAME, "positions": sorted(rows, key=lambda r: r["start"], reverse=True)}


def locked_state(cfg, evaluate, bars, features) -> dict:
    """The locked Kalman rule: its signal now and its forward trades (as forward.py reports them)."""
    rule = cfg.kalman_rule
    cost = rule.cost_ticks * TICK_CENTS
    trades = evaluate({}, FORWARD_START.tz_localize(None), pd.Timestamp("2100-01-01")).attrs.get("trades", pd.DataFrame())
    s = kalman_signal(features, rule)
    window = s.iloc[-rule.quantile_window_bars - 1:-1]
    state = {"signal_s": float(s.iloc[-1]), "long_above": float(window.quantile(1 - rule.tail)),
             "short_below": float(window.quantile(rule.tail)),
             "gap_c": float(features[f"kgap_{rule.memory_sessions}s"].iloc[-1] * bars["W"].iloc[-1]),
             "open": 0, "trades": 0, "net_per_trade_c": np.nan, "net_c_total": 0.0, "history": []}
    if len(trades):
        last = len(bars) - 1
        still_open = ((trades["exit_bar"] == last) & (trades["exit_reason"] == "time")
                      & (trades["exit_bar"] - trades["entry_bar"] < rule.hold_bars))
        closed = trades[~still_open]
        net = closed["move_c"] - cost
        state.update({"open": int(still_open.sum()), "trades": int(len(closed)),
                      "net_per_trade_c": float(net.mean()) if len(net) else np.nan, "net_c_total": float(net.sum())})
        state["history"] = [{"entry_time": str(bars.index[t.entry_bar]), "side": "long" if t.side > 0 else "short",
                             "entry_number": 1, "entry_price": float(bars["W_open"].values[t.entry_bar]),
                             "exit_time": "" if is_open else str(t.exit_time),
                             "exit_reason": "open" if is_open else t.exit_reason, "net_c": float(t.move_c - cost)}
                            for t, is_open in zip(trades.itertuples(), still_open)]
    return state


# ---- the forward track record: append-only, never rewritten
LEDGER_FILE = STRATEGY_DIR / "forward_ledger" / "trades.csv"     # NOT under runs/: tracked by git, commit it
LEDGER_COLUMNS = ["event", "rule", "entry_time", "side", "entry_number", "entry_price", "exit_time", "exit_reason",
                  "net_c", "first_seen_utc", "seen_live", "config_hash", "git_commit", "ctx", "gap_c", "ctx_source"]
LIVE_WINDOW = pd.Timedelta(minutes=45)    # seen within 45 min of the bar that caused it = seen live, not rebuilt later


def update_ledger(cfg, state: dict) -> list[str]:
    """Write each trade's opening and closing ONCE, the first time the engine sees it, with the code version.
    Earlier lines are never changed, with one exception: an "opened" line with no ctx (written before ctx was
    recorded) gets the recomputed ctx / gap once, marked ctx_source = "backfill". If a recompute later disagrees with the ledger (a revised bar, a code change),
    that is reported as an event; the ledger keeps what was seen at the time."""
    from core_quant.config import git_state
    from core_quant.walk_forward import config_hash
    from strategies.wheat_corn_lag.anchored_rule import engine_cfg

    LEDGER_FILE.parent.mkdir(parents=True, exist_ok=True)
    ledger = pd.read_csv(LEDGER_FILE, dtype=str) if LEDGER_FILE.exists() else pd.DataFrame(columns=LEDGER_COLUMNS)
    key = lambda row: f"{row['rule']}|{row['entry_time']}|{row['side']}|{row['entry_number']}"
    if backfill_ctx(ledger, state["anchored"]["history"], key):
        ledger[LEDGER_COLUMNS].to_csv(LEDGER_FILE, index=False)     # same rows, ctx cells filled; appends follow
    opened = {key(row) for _, row in ledger[ledger["event"] == "opened"].iterrows()}
    closed = {key(row): row for _, row in ledger[ledger["event"] == "closed"].iterrows()}
    now = now_utc().floor("s")
    # the code version: commit + the hash of every rule setting (the ledger itself always makes the tree "dirty")
    version = {"config_hash": config_hash(engine_cfg(cfg)), "git_commit": git_state()["commit"]}

    new_lines, events, current = [], [], set()
    for rule_name, trades in [("anchored", state["anchored"]["history"]), ("locked", state["locked"]["history"])]:
        for trade in trades:
            row = {"rule": rule_name, **{name: trade[name] for name in ["entry_time", "side", "entry_number", "entry_price"]}}
            row["entry_number"] = str(row["entry_number"])
            k = key(row)
            current.add(k)
            if k not in opened:
                live = now - pd.Timestamp(trade["entry_time"]) <= LIVE_WINDOW
                at_signal = {"ctx": trade["ctx"], "gap_c": trade["gap_c"], "ctx_source": "at open"} if "ctx" in trade else {}
                new_lines.append({**row, "event": "opened", "first_seen_utc": str(now), "seen_live": live, **version, **at_signal})
            if trade["exit_time"] and k not in closed:
                live = now - pd.Timestamp(trade["exit_time"]) <= LIVE_WINDOW
                new_lines.append({**row, "event": "closed", "exit_time": trade["exit_time"], "exit_reason": trade["exit_reason"],
                                  "net_c": round(trade["net_c"], 2), "first_seen_utc": str(now), "seen_live": live, **version})
            elif k in closed and abs(float(closed[k]["net_c"]) - trade["net_c"]) > 0.5:
                events.append(f"LEDGER CHECK {rule_name} {row['entry_time'][5:16]}: recompute {trade['net_c']:+.1f} c, "
                              f"ledger {float(closed[k]['net_c']):+.1f} c (ledger kept)")
    for k in opened - current:
        events.append(f"LEDGER CHECK {k}: in the ledger, no longer produced by the rule (ledger kept)")
    if new_lines:
        pd.DataFrame(new_lines, columns=LEDGER_COLUMNS).to_csv(LEDGER_FILE, mode="a", header=not LEDGER_FILE.exists(), index=False)
    return events


def backfill_ctx(ledger: pd.DataFrame, history: list[dict], key) -> bool:
    """Fill ctx / gap_c on anchored "opened" lines that have none, from the recompute. Returns True if any changed."""
    for column in ["ctx", "gap_c", "ctx_source"]:
        if column not in ledger:
            ledger[column] = pd.Series(None, index=ledger.index, dtype=object)   # text cells, like the rest (dtype=str)
    recomputed = {key({"rule": "anchored", **r, "entry_number": str(r["entry_number"])}): r for r in history}
    changed = False
    for index, row in ledger.iterrows():
        k = key(row)
        if row["event"] == "opened" and pd.isna(row["ctx"]) and k in recomputed and recomputed[k].get("ctx") is not None:
            ledger.loc[index, ["ctx", "gap_c", "ctx_source"]] = [str(recomputed[k]["ctx"]), str(recomputed[k]["gap_c"]), "backfill"]
            changed = True
    return changed


# ---- the working rule's shadow record: one line per CLOSED forward position, written once (like the ledger)
WORKING_LEDGER = STRATEGY_DIR / "forward_ledger" / "working_shadow.csv"
WORKING_COLUMNS = ["start", "side", "entries", "end", "hold_net_c", "work_net_c", "hold_mae_c", "work_mae_c", "trips",
                   "rule", "first_seen_utc"]


def update_working_ledger(state: dict) -> list[str]:
    """Append each closed shadow position once; earlier lines are never changed."""
    done = pd.read_csv(WORKING_LEDGER, dtype=str) if WORKING_LEDGER.exists() else pd.DataFrame(columns=WORKING_COLUMNS)
    seen = set(done["start"] + "|" + done["side"])
    working = state["anchored"]["working"]
    new = [{**{k: r[k] for k in WORKING_COLUMNS if k in r}, "rule": working["rule"], "first_seen_utc": str(now_utc().floor("s"))}
           for r in working["positions"] if r["status"] == "closed" and f"{r['start']}|{r['side']}" not in seen]
    if new:
        pd.DataFrame(new, columns=WORKING_COLUMNS).round(2).to_csv(WORKING_LEDGER, mode="a", header=not WORKING_LEDGER.exists(), index=False)
    if not seen:                                   # the first run fills in the forward history: no events for it
        return []
    return [f"WORKING (shadow) {r['side']} from {r['start'][5:16]} closed: worked {r['work_net_c']:+.1f} c vs held "
            f"{r['hold_net_c']:+.1f} c" for r in new]


# ---- my discretionary trades ("disc entries"), next to the model. Append-only like the ledger: one "open" line per
# trade and later one "close" line with the same id. Prices in cents; comparisons are before costs.
DISC_FILE = STRATEGY_DIR / "forward_ledger" / "disc_trades.jsonl"
MATCH_WINDOW = pd.Timedelta(hours=2)      # a model trade on the same side entered within 2 h of mine = "the model's trade"
BEANS_SYMBOL = "SOYBEANS.F"               # LSE has beans but no meal / oil, so no bean fair value yet: price only
CORN_SYMBOL = "CORN.F"                    # LSE corn futures front-month price


def log_disc(record: dict) -> None:
    DISC_FILE.parent.mkdir(parents=True, exist_ok=True)
    with DISC_FILE.open("a") as file:
        file.write(json.dumps({"logged_utc": str(now_utc().floor("s")), **record}) + "\n")


def disc_trades(state: dict) -> list[dict]:
    """Each discretionary trade with my result and, for wheat, the anchored rule's nearest trade on the same side.
    entry edge = how many cents better I got in than the model; exit edge = how many cents better I got out."""
    if not DISC_FILE.exists():
        return []
    lines = [json.loads(line) for line in DISC_FILE.read_text().splitlines() if line.strip()]
    trades = {line["id"]: {**line, "exit_time": None, "exit_price": None} for line in lines if line["event"] == "open"}
    for line in lines:
        if line["event"] == "close" and line["id"] in trades:
            trades[line["id"]].update(exit_time=line["exit_time"], exit_price=line["exit_price"])
    price_now = {"wheat": state["anchored"]["wheat"], "beans": state.get("beans", {}).get("price")}

    rows = []
    for trade in trades.values():
        sign = 1 if trade["side"] == "long" else -1
        is_open = trade["exit_price"] is None
        mark = price_now[trade["market"]] if is_open else trade["exit_price"]
        row = {**trade, "open": is_open, "my_c": None if mark is None else sign * (mark - trade["entry_price"]),
               "model": None, "model_c": None, "entry_edge_c": None, "exit_edge_c": None}
        if trade["market"] == "wheat":
            entry = pd.Timestamp(trade["entry_time"])
            near = [h for h in state["anchored"]["history"]
                    if h["side"] == trade["side"] and abs(pd.Timestamp(h["entry_time"]) - entry) <= MATCH_WINDOW]
            if near:
                model = min(near, key=lambda h: abs(pd.Timestamp(h["entry_time"]) - entry))
                model_mark = model["exit_price"] if model.get("exit_price") is not None else price_now["wheat"]
                row.update(model=model, model_c=sign * (model_mark - model["entry_price"]),
                           entry_edge_c=sign * (model["entry_price"] - trade["entry_price"]))
                if not is_open and model.get("exit_price") is not None:
                    row["exit_edge_c"] = sign * (trade["exit_price"] - model["exit_price"])
        rows.append(row)
    return rows


def bean_quote() -> dict:
    """Last beans price (the newest 15-minute bar, possibly still forming: a mark, not a signal)."""
    import os
    from lse import LSE
    bar = LSE(api_key=os.environ["LSE_API_KEY"]).candles(BEANS_SYMBOL, "15m", limit=1, order="desc")[0]
    return {"price": float(bar["close"]), "bar_utc": bar["timestamp"]}


def corn_quote() -> dict:
    """Last corn price (the newest 15-minute bar, possibly still forming: a mark, not a signal)."""
    import os
    from lse import LSE
    bar = LSE(api_key=os.environ["LSE_API_KEY"]).candles(CORN_SYMBOL, "15m", limit=1, order="desc")[0]
    return {"price": float(bar["close"]), "bar_utc": bar["timestamp"]}


def events_between(old: dict | None, new: dict) -> list[str]:
    """What changed since the last update, in words."""
    if old is None:
        return ["engine started"]
    events = []
    a_old, a_new = old["anchored"], new["anchored"]
    old_open = {(p["entry_time"], p["side"]) for p in a_old["positions"]}
    new_open = {(p["entry_time"], p["side"]): p for p in a_new["positions"]}
    for key, p in new_open.items():
        if key not in old_open:
            events.append(f"ANCHORED {p['side'].upper()} entry {p['entry_number']} at z {p['z_at_signal']:+.2f}, "
                          f"{p['entry_price']:.2f} c")
        elif p["status"] == "exit at next open":
            events.append(f"ANCHORED {p['side']} from {key[0][5:16]} closed back at fair value: exit at the next open")
    for row in a_new["history"]:
        if (row["entry_time"], row["side"]) in old_open and row["exit_time"]:
            events.append(f"ANCHORED {row['side']} from {row['entry_time'][5:16]} closed ({row['exit_reason']}): "
                          f"{row['net_c']:+.1f} c net")
    for level in [1.0, 1.5, 2.0]:
        for sign, name in [(1, "long"), (-1, "short")]:
            was, now = (sign * (value if value is not None else np.nan) for value in (a_old["z"], a_new["z"]))
            if np.isfinite(was) and np.isfinite(now) and was < level <= now:
                events.append(f"z crossed {sign * level:+.1f} ({name} side)")
    if a_old["tradable"] != a_new["tradable"]:
        events.append("TRADABLE again" if a_new["tradable"] else "NOT tradable: roll window")
    old_actions = {(r["start"], r["side"]): r["action_now"] for r in a_old.get("working", {}).get("positions", [])}
    for r in a_new.get("working", {}).get("positions", []):
        if r["action_now"] and old_actions.get((r["start"], r["side"])) != r["action_now"]:
            events.append(f"WORKING (shadow) {r['side']} from {r['start'][5:16]}: {r['action_now'].upper()} at the next open "
                          f"(ctx {r['ctx_now']:.2f}, {r['lots_now']} lots on)")
    if old["locked"]["open"] != new["locked"]["open"]:
        events.append(f"LOCKED rule open positions {old['locked']['open']} -> {new['locked']['open']}")
    return events


def append_events(lines: list[str]) -> None:
    with EVENTS_FILE.open("a") as file:
        for line in lines:
            file.write(json.dumps({"time": str(now_utc().floor("s")), "event": line}) + "\n")


def equity_chart(state: dict) -> None:
    equity = state["anchored"]["performance"]["equity"]
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.plot(range(1, len(equity) + 1), equity, marker="o", ms=4, lw=1.6, color="#2a78d6")
    axis.axhline(0, color="grey", lw=0.8)
    axis.set_xlabel("closed trade number")
    axis.set_ylabel("cumulative net cents, 1 contract per trade")
    axis.set_title(f"Anchored rule, forward from {FORWARD_START:%Y-%m-%d}: {len(equity)} closed trades", loc="left")
    figure.tight_layout()
    figure.savefig(LIVE_DIR / "equity.png", dpi=120)
    plt.close(figure)


def update(fetch_new: bool = True) -> dict:
    """One poll: fetch, recompute, write state and events. Returns the new state."""
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load()
    log = io.StringIO()
    with redirect_stdout(log):                     # forward.fetch prints; keep the screen clean, keep the lines
        if fetch_new:
            fetch(cfg)
        live_cfg = replace(cfg, **{field: live_file for field, (_, live_file) in LEGS.items()})
        evaluate, _, bars, features = make_kalman_evaluator(live_cfg, include_holdout=True)
    state = {"updated_utc": str(now_utc().floor("s")), "last_bar_end_utc": str(bars.index[-1]),
             "fetched": fetch_new, "fetch_log": [line for line in log.getvalue().splitlines() if line.strip()],
             "anchored": anchored_state(cfg, bars, features), "locked": locked_state(cfg, evaluate, bars, features)}
    old = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else None
    bean_events = []
    corn_events = []
    state["beans"] = (old or {}).get("beans", {})
    state["corn"] = (old or {}).get("corn", {})
    if fetch_new:
        try:                                        # a beans failure must not stop the wheat update
            state["beans"] = bean_quote()
        except Exception as error:
            bean_events.append(f"BEANS QUOTE FAILED: {error}")
        try:                                        # a corn failure must not stop the wheat update
            state["corn"] = corn_quote()
        except Exception as error:
            corn_events.append(f"CORN QUOTE FAILED: {error}")
    revised = [line for line in state["fetch_log"] if "revised" in line and " 0 closes revised" not in line]
    append_events(events_between(old, state) + revised + bean_events + corn_events + update_ledger(cfg, state)
                  + update_working_ledger(state))
    STATE_FILE.write_text(json.dumps(state, indent=1, default=str).replace("NaN", "null"))
    equity_chart(state)
    return state


def check() -> None:
    """The live files must give the same anchored trades as the validated development files. Compared on trades
    exiting before 2025-12-15: a trade still open when the development data ends (31 Dec) is cut there, but runs
    on in the live files, so the last days cannot match by design."""
    cfg = load()
    start, end = pd.Timestamp("2021-01-21"), pd.Timestamp("2025-12-15")
    results = []
    for files_cfg, with_holdout in [(cfg, False), (replace(cfg, **{f: live for f, (_, live) in LEGS.items()}), True)]:
        _, _, bars, features = make_kalman_evaluator(files_cfg, include_holdout=with_holdout)
        tradable = kalman_signal(features, cfg.kalman_rule).notna()
        evaluate = make_anchored_evaluator(cfg, bars, tradable, slow_signal(cfg, features))
        trades = evaluate({}, start, end).attrs["trades"]
        results.append(trades.assign(entry_time=bars.index[trades["entry_bar"].values])[["entry_time", "side", "move_c"]]
                       .reset_index(drop=True))
    development, live = results
    assert len(development) == len(live) and (development["entry_time"] == live["entry_time"]).all() \
        and np.allclose(development["move_c"], live["move_c"]), "live pipeline differs from the validated rule"
    print(f"OK: live files give the validated anchored trades ({len(live)} trades exiting 2021-01-21 to 2025-12-14, identical)")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
        sys.exit()
    result = update(fetch_new="--no-fetch" not in sys.argv)
    a = result["anchored"]
    print(f"last bar {result['last_bar_end_utc']}: wheat {a['wheat']:.2f}, fair value {a['fair_value']:.2f}, z {a['z']:+.2f}, "
          f"{len(a['positions'])} open; forward {a['performance']['trades']} closed trades. State: {STATE_FILE}")
