"""
work_positions.py
-----------------
Working a position vs holding it: the user's discretionary read of the anchored signal, made mechanical and tested
on every anchored position in the development data (2020-2025). Diagnosis only: nothing is traded or chosen here.

    python -m strategies.wheat_corn_lag.work_positions

A position = the anchored rule's same-side entries that overlap (ctx_window_mae.trade_book). Within it:
  model entries   taken at the model's fill (the entry bar's open) while fewer than 3 lots are held
  trim            ctx <= 0.25 at a bar's close -> sell down to TRIM_TO lots at the next open (dearest lots first)
  re-add          after a trim, ctx >= READD at a bar's close -> buy 1 lot at the next open (max 3); once per trim
  exit            every lot at the model's final fill (the last-exiting entry's exit price)
ctx = the terminal's ctx (20 sessions). Cost 0.35 c per contract round trip (the rule's 1.4 ticks).
"hold" = the same simulator with no trims / re-adds (model entries, one exit at the end): the like-for-like base.
Heat (MAE) = the worst of realised + open P&L over the position, 1 contract per lot, cents.

Variants fixed BEFORE the run: TRIM_TO in {1, 0} x READD in {0.9, 0.8}. Added for a second run, same test:
"2+ lots" = hold a single lot untouched, trim to 0 only while 2 or more lots are on (READD 0.9 / 0.8).
A variant BEATS HOLDING when (1) net per position >= hold's, (2) the worst-10% heat (10th percentile MAE) is
better than hold's, and (3) each of those two holds in >= 4 of the 6 development years.
"""
import numpy as np
import pandas as pd

from core_quant.terminal.cards import context_path
from strategies.wheat_corn_lag.ctx_window_mae import trade_book
from strategies.wheat_corn_lag.kalman_rule import TICK_CENTS
from strategies.wheat_corn_lag.live.engine import CONTEXT_BARS, FORWARD_START
from strategies.wheat_corn_lag.strategy import load

TRIM_AT, MAX_LOTS = 0.25, 3
VARIANTS = {"hold": None, "trim to 1, re-add 0.9": (1, 0.9, 1), "trim to 1, re-add 0.8": (1, 0.8, 1),
            "trim to 0, re-add 0.9": (0, 0.9, 1), "trim to 0, re-add 0.8": (0, 0.8, 1),
            # added after the first run (user's follow-up): hold single lots, trim to 0 only with 2+ lots on
            "2+ lots: trim to 0, re-add 0.9": (0, 0.9, 2), "2+ lots: trim to 0, re-add 0.8": (0, 0.8, 2)}
DEVELOPMENT_END = pd.Timestamp("2026-01-01", tz="UTC")


def work(members: pd.DataFrame, open_, high, low, ctx, cost: float, trim_to: int | None, readd: float | None,
         trim_from: int = 1, close=None, pnl_by_bar=None) -> dict:
    """Run one position bar by bar. trim_to=None = hold (no trims, no re-adds). Trims only fire with >= trim_from lots."""
    side = int(members["side"].iloc[0])
    first, last = int(members["entry_bar"].min()), int(members["exit_bar"].max())
    closer = members.loc[members["exit_bar"].idxmax()]
    exit_price = open_[int(closer["entry_bar"])] + side * closer["move_c"]   # the model's final fill
    entries = members.groupby("entry_bar").size()
    lots, realised, worst, trips, armed, pending = [], 0.0, 0.0, 0, False, None
    marked = 0.0                                   # equity at the previous bar's close (for the daily P&L)
    for bar in range(first, last + 1):
        if pending == "trim":
            keep = sorted(lots, key=lambda p: side * p)[:trim_to]          # long: keep the cheapest
            for price in sorted(lots, key=lambda p: side * p)[trim_to:]:
                realised += side * (open_[bar] - price) - cost
                trips += 1
            lots = keep
        elif pending == "add":
            lots.append(open_[bar])
        pending = None
        for _ in range(int(entries.get(bar, 0))):
            if len(lots) < MAX_LOTS:
                lots.append(open_[bar])
        mark = low[bar] if side > 0 else high[bar]
        worst = min(worst, realised + sum(side * (mark - p) for p in lots))
        if pnl_by_bar is not None and bar < last:    # mark to market at the close; the last bar takes the exit
            now = realised + sum(side * (close[bar] - p) for p in lots)
            pnl_by_bar[bar] += now - marked
            marked = now
        if bar == last or trim_to is None or np.isnan(ctx[bar]):
            continue
        if ctx[bar] <= TRIM_AT and len(lots) > trim_to and len(lots) >= trim_from:
            pending, armed = "trim", True
        elif ctx[bar] >= readd and armed and len(lots) < MAX_LOTS:
            pending, armed = "add", False
    realised += sum(side * (exit_price - p) - cost for p in lots)
    if pnl_by_bar is not None:
        pnl_by_bar[last] += realised - marked
    return {"net_c": realised, "mae_c": worst, "trips": trips + len(lots)}


def summary(results: pd.DataFrame) -> dict:
    return {"positions": len(results), "net_per_position_c": results["net_c"].mean(), "net_total_c": results["net_c"].sum(),
            "win_rate": (results["net_c"] > 0).mean(), "median_MAE_c": results["mae_c"].median(),
            "p10_MAE_c": results["mae_c"].quantile(0.1), "worst_MAE_c": results["mae_c"].min(),
            "share_MAE_worse_20c": (results["mae_c"] <= -20).mean(), "round_trips_per_position": results["trips"].mean()}


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    trades, bars, gap_c = trade_book(with_bars=True)
    ctx = context_path(gap_c, CONTEXT_BARS, bars.index[0]).reindex(bars.index).values
    open_, high, low, close = bars["W_open"].values, bars["W_high"].values, bars["W_low"].values, bars["W"].values
    pnl_by_bar = {name: np.zeros(len(bars)) for name in VARIANTS}       # every position's mark-to-market, summed
    cost = load().anchored_rule.cost_ticks * TICK_CENTS

    rows = []
    for position, members in trades.groupby("position"):
        start = bars.index[int(members["entry_bar"].min())]
        for name, setting in VARIANTS.items():
            trim_to, readd, trim_from = setting if setting else (None, None, 1)
            rows.append({"position": position, "start": start, "year": start.year, "variant": name,
                         **work(members, open_, high, low, ctx, cost, trim_to, readd, trim_from, close, pnl_by_bar[name])})
    results = pd.DataFrame(rows)

    # self-check: holding in the simulator = the model's own trades when every entry exits together
    together = trades.groupby("position")["exit_bar"].nunique() == 1
    model_net = trades.groupby("position")["net_c"].sum()
    hold = results[results["variant"] == "hold"].set_index("position")["net_c"]
    check = (hold[together] - model_net[together]).abs()
    assert check.max() < 1e-6, check.max()

    development = results[results["start"] < DEVELOPMENT_END]
    table = pd.DataFrame({name: summary(group) for name, group in development.groupby("variant", sort=False)}).T
    base = development[development["variant"] == "hold"]
    verdicts = []
    for name in list(VARIANTS)[1:]:
        mine = development[development["variant"] == name]
        net_years = heat_years = 0
        for year in sorted(development["year"].unique()):
            a, b = mine[mine["year"] == year], base[base["year"] == year]
            net_years += a["net_c"].mean() >= b["net_c"].mean()
            heat_years += a["mae_c"].quantile(0.1) > b["mae_c"].quantile(0.1)
        net_ok = table.loc[name, "net_per_position_c"] >= table.loc["hold", "net_per_position_c"]
        heat_ok = table.loc[name, "p10_MAE_c"] > table.loc["hold", "p10_MAE_c"]
        verdicts.append({"variant": name, "net_vs_hold_c": table.loc[name, "net_per_position_c"] - table.loc["hold", "net_per_position_c"],
                         "p10_heat_vs_hold_c": table.loc[name, "p10_MAE_c"] - table.loc["hold", "p10_MAE_c"],
                         "years_net_ok": int(net_years), "years_heat_ok": int(heat_years),
                         "beats_holding": bool(net_ok and heat_ok and net_years >= 4 and heat_years >= 4)})

    print(f"development positions: {base.shape[0]} ({sorted(development['year'].unique())}); "
          f"self-check: hold = model on {int(together.sum())} positions whose entries exit together\n")
    print(table.round(2).to_string(), "\n")
    print(pd.DataFrame(verdicts).round(2).to_string(index=False), "\n")
    by_lots = development.merge(trades.groupby("position")["entry_bar"].size().rename("entries"), left_on="position", right_index=True)
    print("--- net per position by entries the model stacked (cents)")
    print(by_lots.pivot_table(index="entries", columns="variant", values="net_c", aggfunc="mean", sort=False).round(2).to_string(), "\n")
    # Sharpe on DAILY mark-to-market P&L (every development day, flat days = 0), 1 contract per lot, sqrt(252)
    day = pd.Series(bars.index.normalize(), index=bars.index)
    in_dev = bars.index < DEVELOPMENT_END
    sharpe_rows = []
    for name, pnl in pnl_by_bar.items():
        assert abs(pnl.sum() - results.loc[results["variant"] == name, "net_c"].sum()) < 1e-6   # marks add up to net
        daily = pd.Series(pnl[in_dev], index=day[in_dev]).groupby(level=0).sum()
        equity = daily.cumsum()
        yearly = daily.groupby(daily.index.year).apply(lambda d: d.mean() / d.std() * np.sqrt(252))
        sharpe_rows.append({"variant": name, "sharpe": daily.mean() / daily.std() * np.sqrt(252),
                            "mean_day_c": daily.mean(), "sd_day_c": daily.std(), "worst_day_c": daily.min(),
                            "max_drawdown_c": (equity - equity.cummax()).min(),
                            **{f"sharpe_{y}": v for y, v in yearly.items()}})
    print("--- daily mark-to-market, development (Sharpe annualised, sqrt 252)")
    print(pd.DataFrame(sharpe_rows).round(2).to_string(index=False), "\n")
    forward = results[results["start"] >= FORWARD_START]
    print("--- forward positions (net c / MAE c)")
    print(forward.pivot_table(index="start", columns="variant", values=["net_c", "mae_c"], sort=False).round(2).to_string())
