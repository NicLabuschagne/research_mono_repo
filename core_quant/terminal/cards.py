"""
cards.py
--------
The one record every strategy hands to the terminal: a SIGNAL CARD. The screen only groups cards (by market or by
strategy), so a new strategy = one function returning cards; the screen does not change. The same cards could feed
BQuant or a web page later.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class SignalCard:
    market: str                    # "Wheat", "Beans", ...
    strategy: str                  # "Wheat-corn anchored", "Curve structure", ...
    line: str                      # "fast" / "slow": which fair value ("-" if the signal has only one)
    price: float | None            # last value of the INSTRUMENT, market units (cents; a spread for curve signals)
    fair_value: float | None       # None = no fair value (a signal that is not a fair value puts its value in gap)
    gap: float | None              # value - fair value, market units (+ = rich)
    tick: float                    # one tick in market units, so the gap can be shown in ticks
    context: float | None          # how unusual |gap| is: percentile vs the recent window (0..1)
    signal: str                    # "LONG", "SHORT", "flat", "not tradable", "no model", "in development"
    as_of: str                     # time of the last bar the card was computed on (UTC)
    instrument: str = ""           # what price / fair value / gap refer to: "ZW front", "ZW H27-K27", ...
    note: str = ""
    extra: dict = field(default_factory=dict)      # strategy-specific lines for the Strategies view
    # vol-unit card fields (optional; "-" on the grid when a strategy does not set them)
    need_ticks: float | None = None                # minimum |gap| to act on, ticks (e.g. max(9, 0.5 x ATR))
    vol_context: float | None = None               # percentile (0..1) of |gap| / ATR vs the recent window
    day_pct: float | None = None                   # 0-100: price in today's range, in the signal's direction (100 = a short at the high)
    driver: str | None = None                      # what opened the gap over the last hour: Crush / Beans / Diverging
    stop_price: float | None = None                # protective stop for a position taken now
    stop_ticks: float | None = None
    target_price: float | None = None
    target_ticks: float | None = None
    spread_stop_ticks: float | None = None         # beans: get out when the frozen-hedge spread is this far against

    @property
    def gap_ticks(self) -> float | None:
        return None if self.gap is None else self.gap / self.tick

    @property
    def ratio(self) -> float | None:
        """|gap| / the level needed to act: >= 1 = big enough."""
        return None if self.gap is None or not self.need_ticks or pd.isna(self.need_ticks) else abs(self.gap_ticks) / self.need_ticks


def bucket(percentile: float) -> str:
    """Card label of a 0-100 percentile: '.' below 70, D8 70-80, D9 80-90, D10 90-99, X top 1%."""
    if percentile is None or np.isnan(percentile):
        return "-"
    if percentile >= 99:
        return "X"
    if percentile >= 90:
        return "D10"
    if percentile >= 80:
        return "D9"
    if percentile >= 70:
        return "D8"
    return "."


@dataclass
class StrategyDetail:
    """What a strategy shows on the Trade Blotter / Performance tabs. Raw values; the screen formats them
    (a column whose name ends in '(c)' is shown signed and coloured)."""
    strategy: str
    history_columns: list[str]
    history_rows: list[list]
    tearsheet: list[tuple]                          # (measure, forward value, expectation or "-")
    equity: list[float]                             # cumulative net, closed trades in order
    chart: str | None = None                        # a saved equity chart to open with 't'
    closed: list = field(default_factory=list)      # (exit time UTC, net) per closed trade: feeds risk_metrics
    unit: str = "c"                                 # unit of net: "c" cents (wheat), "t" ticks (beans)


MIN_DOWN_DAYS = 5


def risk_metrics(closed: list, unit: str = "c") -> list[tuple]:
    """Risk / return of closed trades, P&L booked on the exit day (no mark-to-market), every weekday from the first
    to the last exit counted (flat days = 0). Units are the trades' own (cents); ratios are annualised on 252 days."""
    if not closed:
        return []
    trades = pd.DataFrame(closed, columns=["time", "net"])
    day = pd.to_datetime(trades["time"], utc=True).dt.tz_convert(None).dt.normalize()
    daily = trades["net"].groupby(day).sum()
    daily = daily.reindex(pd.bdate_range(daily.index.min(), daily.index.max()), fill_value=0.0)
    equity = daily.cumsum()
    max_dd = float((equity - equity.cummax().clip(lower=0)).min())
    per_year = daily.mean() * 252
    downside = np.sqrt((daily.clip(upper=0) ** 2).mean())
    wins, losses = trades.loc[trades["net"] > 0, "net"], trades.loc[trades["net"] < 0, "net"]
    ok = len(daily) >= 2 and daily.std() > 0
    few = (daily < 0).sum() < MIN_DOWN_DAYS            # Sortino / Calmar on a handful of losing days are noise
    thin = f"n/a (< {MIN_DOWN_DAYS} down days)"
    u = f"({unit})"
    return [(f"Net Total {u}", float(trades["net"].sum())), (f"Annualised Net {u}", float(per_year)),
            ("Sharpe", float(daily.mean() / daily.std() * np.sqrt(252)) if ok else None),
            ("Sortino", thin if few else float(daily.mean() / downside * np.sqrt(252))),
            ("Calmar", thin if few else float(per_year / -max_dd)),
            (f"Max Drawdown, Daily {u}", max_dd), ("Profit Factor", float(wins.sum() / -losses.sum()) if len(losses) else None),
            ("Win / Loss Size", float(wins.mean() / -losses.mean()) if len(wins) and len(losses) else None),
            (f"Best Trade {u}", float(trades["net"].max())), (f"Worst Trade {u}", float(trades["net"].min())),
            (f"Best Day {u}", float(daily.max())), (f"Worst Day {u}", float(daily.min())),
            ("Days", f"{int((daily != 0).sum())} active of {len(daily)}")]


def gap_context(gaps: pd.Series, window_bars: int) -> float | None:
    """Percentile of the latest |gap| among the |gap| of the window_bars BEFORE it (0 = smallest, 1 = largest)."""
    values = np.abs(gaps.dropna().values)
    if len(values) < 2:
        return None
    history, now = values[-window_bars - 1:-1], values[-1]
    return float((history < now).mean())


def context_path(gaps: pd.Series, window_bars: int, since: pd.Timestamp) -> pd.Series:
    """gap_context on every bar from since on: what the ctx column read at each of those bars."""
    values = gaps.dropna().abs()
    out = {}
    for i in np.flatnonzero(values.index >= since):
        if i >= 1:
            out[values.index[i]] = float((values.values[max(i - window_bars, 0):i] < values.values[i]).mean())
    return pd.Series(out, dtype=float)


def excursions_c(high: np.ndarray, low: np.ndarray, entry_price: float, side: int) -> tuple[float, float]:
    """(MFE, MAE) in cents over the bars held: best move for us (>= 0) and worst move against us (<= 0)."""
    if side > 0:
        return float(max(high.max() - entry_price, 0.0)), float(min(low.min() - entry_price, 0.0))
    return float(max(entry_price - low.min(), 0.0)), float(min(entry_price - high.max(), 0.0))


def position_excursions(entry_bar, exit_bar, side, entry_price, high: np.ndarray, low: np.ndarray) -> pd.DataFrame:
    """Whole-position heat: same-side entries that overlap in time form one position (first entry until all are
    closed). An entry is open on its bars entry_bar..exit_bar (inclusive, as excursions_c). On each bar the open
    entries are marked at that bar's worst price for the side (low for longs, high for shorts) and summed:
    mae_c = the worst sum (<= 0), cents for 1 contract per entry. Returns one row per position with
    "position" = the label each entry got (position_of, same order as the inputs) in .attrs."""
    trades = pd.DataFrame({"entry_bar": entry_bar, "exit_bar": exit_bar, "side": side, "entry_price": entry_price})
    label = np.full(len(trades), -1)
    rows = []
    for sign in (1, -1):
        same = trades[trades["side"] == sign].sort_values("entry_bar")
        start, end, members = None, -1, []
        for index, t in list(same.iterrows()) + [(None, None)]:
            if t is None or t.entry_bar > end:                      # flat before this entry: close the last position
                if members:
                    group = trades.loc[members]
                    worst, worst_bar, most_open = 0.0, start, 0
                    for bar in range(start, end + 1):
                        live = group[(group["entry_bar"] <= bar) & (group["exit_bar"] >= bar)]
                        mark = low[bar] if sign > 0 else high[bar]
                        pnl = float((sign * (mark - live["entry_price"])).sum())
                        most_open = max(most_open, len(live))
                        if pnl < worst:
                            worst, worst_bar = pnl, bar
                    label[members] = len(rows)
                    rows.append({"side": sign, "first_bar": start, "last_bar": end, "entries": len(members),
                                 "most_open": most_open, "mae_c": worst, "worst_bar": worst_bar})
                if t is None:
                    break
                start, end, members = int(t.entry_bar), int(t.exit_bar), []
            members.append(index)
            end = max(end, int(t.exit_bar))
    positions = pd.DataFrame(rows, columns=["side", "first_bar", "last_bar", "entries", "most_open", "mae_c", "worst_bar"])
    positions.attrs["position_of"] = label
    return positions


if __name__ == "__main__":
    # self-check: the last value is ranked against the earlier ones only
    gaps = pd.Series([1.0, -2.0, 3.0, -4.0, 2.5])
    assert gap_context(gaps, 4) == 0.5                      # |2.5| beats 1 and 2, not 3 and 4
    assert gap_context(pd.Series([5.0, -10.0]), 10) == 1.0
    path = context_path(pd.Series([1.0, -2.0, 3.0, -4.0, 2.5], index=pd.RangeIndex(5)), 4, 2)
    assert path.loc[4] == gap_context(gaps, 4) and path.loc[2] == 1.0 and list(path.index) == [2, 3, 4]
    assert excursions_c(np.array([603.0, 601.0]), np.array([596.0, 598.0]), 600.0, 1) == (3.0, -4.0)
    assert excursions_c(np.array([603.0, 601.0]), np.array([596.0, 598.0]), 600.0, -1) == (4.0, -3.0)
    # two overlapping longs (100 then 95) and a later one: worst bar 2 has low 94 -> (94-100) + (94-95) = -7
    high_, low_ = np.array([101.0, 99, 96, 97, 99, 99, 99]), np.array([99.0, 96, 94, 95, 98, 97, 98])
    pos = position_excursions([0, 2, 5], [3, 4, 6], [1, 1, 1], [100.0, 95.0, 98.0], high_, low_)
    assert list(pos["mae_c"]) == [-7.0, -1.0] and list(pos["entries"]) == [2, 1] and list(pos.attrs["position_of"]) == [0, 0, 1]
    card = SignalCard("Wheat", "test", "fast", 600.0, 592.5, 7.5, 0.25, 0.9, "SHORT", "2026-11-18")
    assert card.gap_ticks == 30
    # Mon +3, Tue -1 (2 trades), Wed flat, Thu +2: equity 3, 2, 2, 4 -> max DD -1, profit factor 6/2
    m = dict(risk_metrics([("2026-12-07 10:00", 3.0), ("2026-12-08 10:00", -2.0), ("2026-12-08 15:00", 1.0),
                           ("2026-12-10 10:00", 2.0)]))
    assert m["Net Total (c)"] == 4.0 and m["Max Drawdown, Daily (c)"] == -1.0 and m["Profit Factor"] == 3.0
    assert m["Days"] == "3 active of 4" and np.isclose(m["Annualised Net (c)"], 252.0)
    print("cards.py self-check OK")
