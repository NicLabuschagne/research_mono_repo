"""
exit_study.py
-------------
Does a "gap closed" exit improve the bean BASELINE? Development data only (Jan 2021 - Nov 2024), the baseline's own
signals and fills (ledger.exit_of logic), NO time stop in every variant.

    python -m strategies.bean_divergence.exit_study

Fixed BEFORE the run (trader + Claude, 2026-12-15), one setting each, no grid:
  BASE      stop max(14, 1.0 ATR) / target max(9, 1.0 ATR), nothing else (the ledger's rule)
  GAP       BASE, OR: at a 15-min close where the live gap has closed (side x gap <= 0: fair value and price met, either
            way), exit at the next bar's open, 1 tick cost, no slip. "ATR or fair value, whichever first."
  SCRATCH   BASE, OR: the gap has closed AND price is still near the entry (|open P&L at that close| <= 0.25 x the entry
            ATR): exit at the next bar's open. The trader's case: fair value came to price, price did not move, so
            the reason for the trade is gone. A gap that closes with the trade clearly up or down keeps BASE.
Stop / target are checked inside each bar first (stop first), the gap check at the bar's close.
PASS (per variant vs BASE, same trades paired): the mean per-trade difference is > 0 in BOTH halves (2021-22,
2023-Nov24) AND its t-stat over all trades is >= 2.0. Two variants tested: a pass at t 2.0 is still a lead for
forward tracking, not proof. Pass = shadow it in the ledger next to the baseline; fail = report and change nothing.
"""
import numpy as np
import pandas as pd

from strategies.bean_divergence.fair_value import TICK_CENTS, half_label, load
from strategies.bean_divergence.ledger import STOP_SLIP_TICKS, signal_table
from strategies.bean_divergence.triggers import build, gap_events

SCRATCH_ATR = 0.25
VARIANTS = ["BASE", "GAP", "SCRATCH"]


def run(o, h, l, c, gap, start: int, side: int, stop_t: float, target_t: float, atr: float, cost: float, variant: str):
    """One trade from the open of `start` (side +1 = beans rich = SHORT). Returns (net ticks, exit reason, bars held)
    or None if still open at the end of the data."""
    entry = o[start]
    stop, target = entry + side * stop_t * TICK_CENTS, entry - side * target_t * TICK_CENTS
    for t in range(start, len(o)):
        if (h[t] >= stop) if side > 0 else (l[t] <= stop):
            fill = max(o[t], stop) if side > 0 else min(o[t], stop)
            return -side * (fill - entry) / TICK_CENTS - cost - STOP_SLIP_TICKS, "stop", t - start + 1
        if (l[t] <= target) if side > 0 else (h[t] >= target):
            fill = min(o[t], target) if side > 0 else max(o[t], target)
            return -side * (fill - entry) / TICK_CENTS - cost, "target", t - start + 1
        if variant != "BASE" and t + 1 < len(o) and side * gap[t] <= 0:
            near = abs(c[t] - entry) / TICK_CENTS <= SCRATCH_ATR * atr
            if variant == "GAP" or near:
                return -side * (o[t + 1] - entry) / TICK_CENTS - cost, "gap closed", t - start + 2
    return None


if __name__ == "__main__":
    # self-check: a short at 100, gap closes at bar 0's close with price at 99.95 (near): SCRATCH exits at bar 1's open
    o, h, l, c = (np.array(v) for v in ([100.0, 99.9, 99.0], [100.1, 100.0, 99.5], [99.8, 99.8, 98.5], [99.95, 99.9, 99.0]))
    g = np.array([-0.5, -1.0, -1.0])
    net, how, held = run(o, h, l, c, g, 0, 1, 8, 8, 4.0, 1.0, "SCRATCH")
    assert np.isclose(net, 0.4 - 1.0) and how == "gap closed" and held == 2      # (100 - 99.9) / 0.25 = 0.4 ticks
    assert run(o, h, l, c, g, 0, 1, 8, 8, 4.0, 1.0, "BASE") is None              # BASE: target 98.0 never touched
    cfg = load()
    r = cfg.research
    bars, _, _, _, _ = build(cfg, live=True)
    card = signal_table(bars)
    o, h, l, c = (bars[f"ZS_adj_{k}"].values for k in ("open", "high", "low", "close"))
    gap, sid = card["gap"].values, bars["session_id"].values
    dev = (bars["trading_date"] >= pd.Timestamp(cfg.split.development_start)).values
    half = half_label(bars["trading_date"])

    rows = []
    for b, side in gap_events(gap, card["entry_level"].values, sid, r.rearm_share):
        if not dev[b] or np.isnan(card["atr"].iloc[b]) or b + 1 >= len(bars) or sid[b + 1] != sid[b]:
            continue
        row = {"bar": b, "half": half[b], "session": bars["session_type"].iloc[b]}
        for v in VARIANTS:
            out = run(o, h, l, c, gap, b + 1, side, card["stop_ticks"].iloc[b], card["target_ticks"].iloc[b],
                      card["atr"].iloc[b], r.cost_ticks, v)
            row[v], row[f"{v}_how"], row[f"{v}_bars"] = out if out else (np.nan, "open", np.nan)
        rows.append(row)
    t = pd.DataFrame(rows).dropna(subset=VARIANTS)
    weeks = bars.loc[dev, "trading_date"].nunique() / 5
    print(f"development trades: {len(t)} ({len(t) / weeks:.1f} a week); halves {t['half'].value_counts().to_dict()}\n")

    summary = {}
    for v in VARIANTS:
        net = t[v]
        summary[v] = {"net/trade": net.mean(), "win": (net > 0).mean(), "avg win": net[net > 0].mean(),
                      "avg loss": net[net < 0].mean(), "worst": net.min(), "hold (h)": t[f"{v}_bars"].median() / 4,
                      "share gap-closed": (t[f"{v}_how"] == "gap closed").mean(), "net total": net.sum(),
                      **{f"net/trade {k}": part[v].mean() for k, part in t.groupby("half")}}
    print(pd.DataFrame(summary).T.round(2).to_string(), "\n")

    for v in ["GAP", "SCRATCH"]:
        d = t[v] - t["BASE"]
        halves = {k: part[v].mean() - part["BASE"].mean() for k, part in t.groupby("half")}
        tstat = d.mean() / d.std() * np.sqrt(len(d))
        ok = all(x > 0 for x in halves.values()) and tstat >= 2.0
        print(f"{v} vs BASE: mean difference {d.mean():+.2f} t per trade (t {tstat:.2f}); by half "
              f"{ {k: round(x, 2) for k, x in halves.items()} } -> {'PASS' if ok else 'FAIL'}")
        hit = t[t[f"{v}_how"] == "gap closed"]
        print(f"   trades it exits early: {len(hit)} ({len(hit) / len(t):.0%}). Their net: {v} {hit[v].mean():+.2f} t vs "
              f"BASE {hit['BASE'].mean():+.2f} t; BASE ended them {hit['BASE_how'].value_counts(normalize=True).round(2).to_dict()}")
        by_session = {s: round(part[v].mean() - part["BASE"].mean(), 2) for s, part in t.groupby("session")}
        print(f"   difference by entry session: {by_session}\n")
