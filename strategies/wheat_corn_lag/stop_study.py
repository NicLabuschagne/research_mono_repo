"""
stop_study.py
-------------
A safety stop for adverse shocks on the WORKED rule (live/working.py SHADOW), tested on every anchored position in
the development data (2020-2025). Holdouts A and B are spent; after this, forward tracking only.

    python -m strategies.wheat_corn_lag.stop_study

Fixed BEFORE the run (2026-12-14), one setting each, no grid:
  safety stop   one stop on the whole position at the average entry price -/+ STOP_K x sigma.
                sigma = the median session range (high - low, cents) of the 20 completed sessions before the
                position's first entry, fixed for the position. STOP_K 2.5 (2.5 x a median 16.5 c range = about
                41 c, near the 99th percentile of single-entry heat). Stop order: fills at the level, or at the open if
                the bar opens through it, then 1 tick worse. Once stopped, the position takes no more lots.
  WASDE window  USDA's WASDE release (12:00 ET, dates from data/raw/wasde). At the open of the bar starting 11:30 ET,
                sell down to 1 lot; no new lots (model entries or re-adds) fill on the bars starting 11:30, 11:45 or
                12:00 ET. A skipped model entry is not taken later.
Variants: worked (base), + stop, + WASDE, + stop + WASDE (the recommendation; the verdict is on this one).
The combination PASSES when, on development and against "worked":
  (1) max drawdown of the daily mark-to-market is no worse, (2) the worst position's net is better,
  (3) net per position falls by no more than 0.5 c, (4) the daily Sharpe falls by no more than 0.10.
Pass = add it to the live shadow track next to "worked". Fail = report it and change nothing.
Expectation set in advance: a wide stop costs a little net (stopped trades sometimes recover); it is insurance.
RESULT of that run: FAIL (the per-lot stop fired once in 310 positions; README log 2026-12-14).

SECOND LOOK, fixed before its run (trader, 2026-12-14; same development data, so weaker evidence):
  position cap  "+ 60 c cap": stop where the position's TOTAL P&L reaches -60 c ($3,000 at 1 contract a lot),
                whatever the number of lots; same fill rule; no WASDE window. Same four pass checks vs "worked".
"""
import numpy as np
import pandas as pd

from core_quant.terminal.cards import context_path
from strategies.wheat_corn_lag.ctx_window_mae import trade_book
from strategies.wheat_corn_lag.kalman_rule import TICK_CENTS
from strategies.wheat_corn_lag.live.engine import CONTEXT_BARS, FORWARD_START
from strategies.wheat_corn_lag.live.working import SHADOW, work
from strategies.wheat_corn_lag.strategy import load
from strategies.wheat_corn_lag.work_positions import DEVELOPMENT_END, summary

STOP_K, SIGMA_SESSIONS = 2.5, 20
WASDE_FILES = "data/raw/wasde/**/*.csv"
VARIANTS = {"worked": (False, False), "+ stop": (True, False), "+ WASDE": (False, True), "+ stop + WASDE": (True, True),
            "+ 60 c cap": ("cap", False)}
CAP_C = 60.0


def session_sigma(bars: pd.DataFrame) -> np.ndarray:
    """Per bar: the median high-low range of the SIGMA_SESSIONS completed sessions before this bar's session."""
    ranges = bars.groupby("session").agg(high=("W_high", "max"), low=("W_low", "min"))
    before = (ranges["high"] - ranges["low"]).shift(1).rolling(SIGMA_SESSIONS).median()
    return before.reindex(bars["session"]).values


def wasde_bars(bars: pd.DataFrame) -> tuple[set, set]:
    """(cut bars, blocked bars) as bar positions. Bars are labelled by their END time; a 15-minute bar starting
    11:30 ET ends 11:45 ET."""
    import glob
    files = glob.glob(WASDE_FILES, recursive=True)
    dates = pd.concat(pd.read_csv(f, usecols=["ReleaseDate", "ReleaseTime"]) for f in files).drop_duplicates()
    release = (pd.to_datetime(dates["ReleaseDate"], format="mixed") + pd.to_timedelta(dates["ReleaseTime"].str[:8]))
    release = release.drop_duplicates().dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    end = pd.Series(range(len(bars)), index=bars.index)
    cut, blocked = set(), set()
    for r in release:
        window = end[(end.index >= r - pd.Timedelta(minutes=15)) & (end.index <= r + pd.Timedelta(minutes=15))]
        blocked.update(window.values)                                 # bars ending 11:45, 12:00, 12:15 ET
        if len(window):
            cut.add(int(window.iloc[0]))
    return cut, blocked


def daily_table(pnl_by_bar: dict, bars: pd.DataFrame) -> pd.DataFrame:
    day = pd.Series(bars.index.normalize(), index=bars.index)
    in_dev = bars.index < DEVELOPMENT_END
    rows = []
    for name, pnl in pnl_by_bar.items():
        daily = pd.Series(pnl[in_dev], index=day[in_dev]).groupby(level=0).sum()
        equity = daily.cumsum()
        rows.append({"variant": name, "sharpe": daily.mean() / daily.std() * np.sqrt(252), "worst_day_c": daily.min(),
                     "max_drawdown_c": (equity - equity.cummax()).min()})
    return pd.DataFrame(rows).set_index("variant")


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    trades, bars, gap_c = trade_book(with_bars=True)
    ctx = context_path(gap_c, CONTEXT_BARS, bars.index[0]).reindex(bars.index).values
    open_, high, low, close = bars["W_open"].values, bars["W_high"].values, bars["W_low"].values, bars["W"].values
    sigma = session_sigma(bars)
    cut, blocked = wasde_bars(bars)
    cost = load().anchored_rule.cost_ticks * TICK_CENTS
    pnl_by_bar = {name: np.zeros(len(bars)) for name in VARIANTS}

    rows = []
    for position, members in trades.groupby("position"):
        first = int(members["entry_bar"].min())
        span = set(range(first, int(members["exit_bar"].max()) + 1))
        for name, (use_stop, use_wasde) in VARIANTS.items():
            result = work(members, open_, high, low, ctx, cost, **SHADOW, close=close, pnl_by_bar=pnl_by_bar[name],
                          stop_k=STOP_K if use_stop is True else None,
                          stop_total=CAP_C if use_stop == "cap" else None, sigma=sigma[first], slip=TICK_CENTS,
                          blocked=blocked & span if use_wasde else frozenset(), cut_bars=cut & span if use_wasde else frozenset())
            rows.append({"position": position, "start": bars.index[first], "year": bars.index[first].year,
                         "variant": name, "sigma_c": sigma[first], "wasde": bool(cut & span), **result})
    results = pd.DataFrame(rows)
    for name, pnl in pnl_by_bar.items():                      # the daily marks add up to the positions' net
        assert abs(pnl.sum() - results.loc[results["variant"] == name, "net_c"].sum()) < 1e-6
    assert results["sigma_c"].notna().all(), "a position starts before 20 sessions of history"

    development = results[results["start"] < DEVELOPMENT_END]
    table = pd.DataFrame({name: {**summary(g), "worst_net_c": g["net_c"].min(), "stops": int(g["stopped"].sum())}
                          for name, g in development.groupby("variant", sort=False)}).T
    table = table.join(daily_table(pnl_by_bar, bars))
    print(f"development positions: {int(table.loc['worked', 'positions'])}, {development['year'].min()}-"
          f"{development['year'].max()}; sigma median {development['sigma_c'].median():.1f} c "
          f"(stop about {STOP_K * development['sigma_c'].median():.0f} c from the average entry); "
          f"positions spanning a WASDE release: {int(development.loc[development['variant'] == 'worked', 'wasde'].sum())}\n")
    print(table[["positions", "net_per_position_c", "net_total_c", "win_rate", "p10_MAE_c", "worst_MAE_c", "worst_net_c",
                 "stops", "sharpe", "worst_day_c", "max_drawdown_c"]].round(2).to_string(), "\n")

    base = table.loc["worked"]
    for tested in ["+ stop + WASDE", "+ 60 c cap"]:
        combo = table.loc[tested]
        checks = {"(1) max drawdown no worse": combo["max_drawdown_c"] >= base["max_drawdown_c"],
                  "(2) worst position better": combo["worst_net_c"] > base["worst_net_c"],
                  "(3) net per position down <= 0.5 c": base["net_per_position_c"] - combo["net_per_position_c"] <= 0.5,
                  "(4) Sharpe down <= 0.10": base["sharpe"] - combo["sharpe"] <= 0.10}
        for check, ok in checks.items():
            print(f"  {'PASS' if ok else 'FAIL'}  {check}")
        print(f"VERDICT ({tested} vs worked): {'PASS' if all(checks.values()) else 'FAIL'}\n")

    wide = development.pivot(index="position", columns="variant", values="net_c")
    stopped = development[(development["variant"] == "+ 60 c cap") & development["stopped"]].set_index("position")
    print("--- every position the 60 c cap stopped: worked net vs stopped net (cents)")
    print(stopped[["start", "sigma_c"]].assign(worked=wide.loc[stopped.index, "worked"], stopped=stopped["net_c"],
                                               difference=stopped["net_c"] - wide.loc[stopped.index, "worked"])
          .round(1).to_string(), "\n")
    print("--- net per year by variant (cents)")
    print(development.pivot_table(index="year", columns="variant", values="net_c", aggfunc="sum", sort=False).round(0).to_string(), "\n")
    forward = results[results["start"] >= FORWARD_START]
    print("--- forward positions (net c), not part of the verdict")
    print(forward.pivot_table(index="start", columns="variant", values="net_c", sort=False).round(1).to_string())
