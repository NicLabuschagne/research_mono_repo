"""
ctx_window_mae.py
-----------------
Does a stretched gap at the signal (high ctx) mean less heat (MAE) on the anchored rule's trades, and which ctx
window shows it best? Diagnosis only: nothing is chosen or traded here.

    python -m strategies.wheat_corn_lag.ctx_window_mae

ctx_w = percentile of |fast gap| at the signal bar among the previous w sessions (the terminal's ctx uses w = 20).
Trades = the anchored rule on the live bar files, all history (development 2021-2025, 2026 holdout periods already
spent, forward from FORWARD_START). MAE / MFE over the bars held (entry bar's open through the exit bar), cents.

Rule fixed BEFORE the run: a window MATTERS when the top third of ctx has a median MAE at least 1.5 c smaller
(less heat) than the bottom third, AND the same sign holds in >= 4 of the 6 development years (2020-2025).
Whole position: same-side entries that overlap form one position; its MAE sums every open entry at each bar's
worst price (1 contract per entry, the rule allows up to 3), in cents and dollars ($50 per cent on ZW).
Caveat known in advance: higher ctx may just mean a bigger |z|, and trades that close sooner have less time to
take heat; spearman(ctx, |z|) and the median hold are printed so the overlap is visible.
"""
import io
from contextlib import redirect_stdout
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from core_quant.terminal.cards import excursions_c, position_excursions
from strategies.wheat_corn_lag.anchored_rule import anchored_book, anchored_gap, anchored_signal, slow_signal
from strategies.wheat_corn_lag.features import BARS_PER_SESSION
from strategies.wheat_corn_lag.forward import LEGS
from strategies.wheat_corn_lag.kalman_rule import TICK_CENTS, kalman_signal, make_kalman_evaluator
from strategies.wheat_corn_lag.live.engine import FORWARD_START
from strategies.wheat_corn_lag.strategy import load

WINDOWS_SESSIONS = [2, 5, 10, 20, 40]
MATTERS_C, MATTERS_YEARS = 1.5, 4


def trade_book(with_bars: bool = False):
    """Every anchored trade with |z|, hold, net, MFE / MAE and ctx at the signal bar for each window.
    with_bars=True also returns the bars and the fast gap in cents: (trades, bars, gap_c)."""
    cfg = load()
    live_cfg = replace(cfg, **{field: live_file for field, (_, live_file) in LEGS.items()})
    with redirect_stdout(io.StringIO()):
        _, _, bars, features = make_kalman_evaluator(live_cfg, include_holdout=True)
    rule = cfg.anchored_rule
    gap = anchored_gap(bars, rule)
    z = anchored_signal(gap, rule, kalman_signal(features, cfg.kalman_rule).notna())
    trades = anchored_book(bars, z, rule, slow_signal(cfg, features))
    trades = trades[trades["exit_reason"] != "roll"].copy()          # still open at the end of the data

    price, high, low, open_ = bars["W"].values, bars["W_high"].values, bars["W_low"].values, bars["W_open"].values
    gap_c = pd.Series(price - price * np.exp(-gap.values), index=bars.index)
    values = gap_c.dropna().abs()
    signal_pos = values.index.get_indexer(bars.index[trades["entry_bar"].values - 1])   # the bar before the entry

    trades["entry_time"] = bars.index[trades["entry_bar"].values]
    trades["year"] = trades["entry_time"].dt.year
    trades["abs_z"] = np.abs(z.values[trades["entry_bar"].values - 1])
    trades["hold_sessions"] = (trades["exit_bar"] - trades["entry_bar"]) / BARS_PER_SESSION
    trades["net_c"] = trades["move_c"] - rule.cost_ticks * TICK_CENTS
    excursions = [excursions_c(high[t.entry_bar:t.exit_bar + 1], low[t.entry_bar:t.exit_bar + 1], open_[t.entry_bar], t.side)
                  for t in trades.itertuples()]
    trades["mfe_c"], trades["mae_c"] = [e[0] for e in excursions], [e[1] for e in excursions]
    stacks = position_excursions(trades["entry_bar"].values, trades["exit_bar"].values, trades["side"].values,
                                 open_[trades["entry_bar"].values], high, low)
    trades["position"] = stacks.attrs.pop("position_of")      # an array in attrs breaks pandas' attrs merging
    trades["position_mae_c"] = stacks["mae_c"].values[trades["position"].values]
    stacks["start"], stacks["worst_time"] = bars.index[stacks["first_bar"].values], bars.index[stacks["worst_bar"].values]
    stacks["net_c"] = trades.groupby("position")["net_c"].sum().reindex(stacks.index).values
    trades.attrs["positions"] = stacks
    for w in WINDOWS_SESSIONS:
        n = w * BARS_PER_SESSION
        trades[f"ctx_{w}"] = [(values.values[max(p - n, 0):p] < values.values[p]).mean() if p > 0 else np.nan
                              for p in signal_pos]
    return (trades, bars, gap_c) if with_bars else trades


def thirds(trades: pd.DataFrame, column: str) -> pd.DataFrame:
    """Outcomes by thirds of a ctx column (pooled cut points)."""
    third = pd.qcut(trades[column].rank(method="first"), 3, labels=["low", "mid", "high"])
    return trades.groupby(third, observed=True).agg(
        trades=("mae_c", "size"), ctx_from=(column, "min"), ctx_to=(column, "max"),
        median_MAE_c=("mae_c", "median"), share_MAE_worse_10c=("mae_c", lambda x: (x <= -10).mean()),
        median_MFE_c=("mfe_c", "median"), net_per_trade_c=("net_c", "mean"), win_rate=("net_c", lambda x: (x > 0).mean()),
        median_hold_sessions=("hold_sessions", "median"))


def position_heat(positions: pd.DataFrame) -> pd.DataFrame:
    """Whole-position MAE (all entries summed, 1 contract each) by how many entries the position stacked."""
    def row(group):
        mae = group["mae_c"]
        return pd.Series({"positions": len(group), "median_MAE_c": mae.median(), "p90_MAE_c": mae.quantile(0.1),
                          "worst_MAE_c": mae.min(), "worst_MAE_usd": mae.min() * 50,       # ZW: $50 per cent
                          "share_worse_10c": (mae <= -10).mean(), "share_worse_20c": (mae <= -20).mean(),
                          "net_per_position_c": group["net_c"].mean(), "win_rate": (group["net_c"] > 0).mean()})
    table = positions.groupby("most_open").apply(row, include_groups=False)
    table.loc["all"] = row(positions)
    return table


def study(trades: pd.DataFrame) -> pd.DataFrame:
    """One line per window: high-vs-low third MAE gap, years agreeing, rank correlations, verdict."""
    development = trades[trades["entry_time"] < pd.Timestamp("2026-01-01", tz="UTC")]
    forward = trades[trades["entry_time"] >= FORWARD_START]
    lines = []
    for w in WINDOWS_SESSIONS:
        column = f"ctx_{w}"
        table = thirds(development, column)
        difference = table.loc["high", "median_MAE_c"] - table.loc["low", "median_MAE_c"]   # > 0 = less heat at high ctx
        years = 0
        for _, year in development.groupby("year"):
            if len(year) >= 9:
                t = thirds(year, column)
                years += np.sign(t.loc["high", "median_MAE_c"] - t.loc["low", "median_MAE_c"]) == np.sign(difference)
        lines.append({"window_sessions": w, "high_minus_low_MAE_c": difference, "years_same_sign": int(years),
                      "spearman_ctx_MAE": spearmanr(development[column], development["mae_c"], nan_policy="omit")[0],
                      "spearman_ctx_absz": spearmanr(development[column], development["abs_z"], nan_policy="omit")[0],
                      "forward_spearman_ctx_MAE": spearmanr(forward[column], forward["mae_c"], nan_policy="omit")[0] if len(forward) > 2 else np.nan,
                      "matters": bool(difference >= MATTERS_C and years >= MATTERS_YEARS)})
    return pd.DataFrame(lines)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    trades = trade_book()
    development = trades[trades["entry_time"] < pd.Timestamp("2026-01-01", tz="UTC")]
    print(f"anchored trades: {len(trades)} closed ({len(development)} development, "
          f"{(trades['entry_time'] >= FORWARD_START).sum()} forward); years {sorted(development['year'].unique())}\n")
    print(study(trades).round(2).to_string(index=False), "\n")
    for w in WINDOWS_SESSIONS:
        print(f"--- ctx over {w} sessions, development, by thirds")
        print(thirds(development, f"ctx_{w}").round(2).to_string(), "\n")
    positions = trades.attrs["positions"]
    dev_positions = positions[positions["start"] < pd.Timestamp("2026-01-01", tz="UTC")]
    print("--- whole-position MAE, development, by most entries open at once (p90 = the worst 10% start here)")
    print(position_heat(dev_positions).round(2).to_string(), "\n")
    print("--- the 8 worst development positions")
    print(dev_positions.nsmallest(8, "mae_c")[["start", "worst_time", "side", "entries", "most_open", "mae_c", "net_c"]]
          .assign(mae_usd=lambda x: x["mae_c"] * 50).to_string(index=False), "\n")
    forward = trades[trades["entry_time"] >= FORWARD_START]
    print("--- forward trades")
    print(forward[["entry_time", "side", "abs_z", "position_mae_c", "ctx_2", "ctx_5", "ctx_10", "ctx_20", "ctx_40", "mae_c", "mfe_c", "net_c"]]
          .round(2).to_string(index=False))
