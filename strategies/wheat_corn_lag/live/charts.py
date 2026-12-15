"""
charts.py
---------
Wheat 15-minute candles with the anchored rule's ledger trades on top, and the fast-gap ctx underneath, as an
interactive HTML page (zoom, pan, hover) for the terminal's Charts tab. Reads the live bar file and the forward
ledger; writes only runs/live/wheat_trades.html.

Bar times are END times (UTC), as everywhere in this strategy. An entry fills at the open of its bar; a fair-value
exit fills at the open of the bar AFTER exit_time (so its ✕ is drawn there), a time exit at the exit bar's close.
Every anchored-rule trade in the ledger is drawn (seen live or caught up on a re-run).

ledger_trades() is also the table for analysis: one row per trade with ctx / gap at the signal, MFE / MAE, net.
  MFE c = best move for us while held (>= 0), MAE c = worst move against us (<= 0), from the entry bar's open
  through the exit bar (open trades: through the last bar). Bars as the vendor serves them NOW (revised by 1-4
  ticks for ~8 sessions), so a recent trade's MFE / MAE can move by a tick.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core_quant.terminal.cards import context_path, excursions_c
from core_quant.utilities import data_path
from strategies.wheat_corn_lag.forward import LEGS
from strategies.wheat_corn_lag.kalman_rule import TICK_CENTS
from strategies.wheat_corn_lag.live.engine import CONTEXT_BARS, LEDGER_FILE, LIVE_DIR
from strategies.wheat_corn_lag.strategy import load

COLOUR = "#58a6ff"


def wheat_bars() -> pd.DataFrame:
    """Live wheat 15-minute OHLC indexed by bar END time (the vendor stamps the open)."""
    bars = pd.read_parquet(data_path("raw")["path"] / LEGS["wheat_file"][1])
    bars.index = pd.DatetimeIndex(pd.to_datetime(bars["time"], utc=True) + pd.Timedelta(minutes=15), name="bar_end")
    return bars[["open", "high", "low", "close"]]


def ledger_trades(bars: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per anchored trade in the ledger: entry, ctx / gap at the signal, exit, net, MFE / MAE (cents)."""
    bars = wheat_bars() if bars is None else bars
    ledger = pd.read_csv(LEDGER_FILE)
    key = ["rule", "entry_time"]
    opened = ledger[(ledger["event"] == "opened") & (ledger["rule"] == "anchored")]
    opened = opened.drop_duplicates(key)[key + ["side", "entry_number", "entry_price", "ctx", "gap_c", "ctx_source"]]
    closed = ledger[ledger["event"] == "closed"].drop_duplicates(key)[key + ["exit_time", "exit_reason", "net_c"]]
    trades = opened.merge(closed, on=key, how="left")
    for column in ["entry_time", "exit_time"]:
        trades[column] = pd.to_datetime(trades[column], utc=True)
    trades["sign"] = trades["side"].map({"long": 1, "short": -1})

    mfe, mae = [], []
    for t in trades.itertuples():
        held = bars.loc[t.entry_time:(t.exit_time if pd.notna(t.exit_time) else bars.index[-1])]
        best, worst = excursions_c(held["high"].values, held["low"].values, t.entry_price, t.sign) if len(held) else (np.nan, np.nan)
        mfe.append(best)
        mae.append(worst)
    trades["mfe_c"], trades["mae_c"] = mfe, mae
    return trades.sort_values("entry_time").reset_index(drop=True)


def wheat_trades_chart() -> str:
    """Write the chart and return its path."""
    from strategies.wheat_corn_lag.live.cards import gap_histories     # slow (rebuilds the features): only when drawing

    bars = wheat_bars()
    trades = ledger_trades(bars)
    start = trades["entry_time"].min() - pd.Timedelta(days=1) if len(trades) else bars.index[-1] - pd.Timedelta(days=3)
    bars = bars[bars.index >= start]
    gaps = gap_histories()["fast"]
    ctx = context_path(gaps, CONTEXT_BARS, start)
    cost = load().anchored_rule.cost_ticks * TICK_CENTS

    # x as text labels so closed-market hours take no space (a category axis, like price_chart's side-by-side bars)
    label = lambda t: t.strftime("%d %b %H:%M")
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    figure.add_trace(go.Candlestick(x=bars.index.map(label), open=bars["open"], high=bars["high"], low=bars["low"],
                                    close=bars["close"], name="wheat 15m",
                                    increasing_line_color="#3fb950", decreasing_line_color="#f85149"), row=1, col=1)

    figure.add_trace(go.Scatter(
        x=trades["entry_time"].map(label), y=trades["entry_price"], mode="markers", name="entry",
        marker=dict(symbol=["triangle-up" if s > 0 else "triangle-down" for s in trades["sign"]], size=13,
                    color=COLOUR, line=dict(color="black", width=1)),
        text=[f"{t.side} #{t.entry_number} in @ {t.entry_price} · ctx {t.ctx:.2f} · gap {t.gap_c:+.1f} c"
              f"<br>MFE {t.mfe_c:+.2f} c · MAE {t.mae_c:+.2f} c" for t in trades.itertuples()],
        hoverinfo="text+x"), row=1, col=1)

    done = trades[trades["exit_time"].notna()]
    exit_price = done["entry_price"] + done["sign"] * (done["net_c"] + cost)        # net_c is after cost
    # a fair-value exit fills at the next bar's open: draw it on that bar
    fill_bar = [bars.index[min(bars.index.searchsorted(t.exit_time, side="right"), len(bars) - 1)]
                if t.exit_reason == "fair value" else t.exit_time for t in done.itertuples()]
    figure.add_trace(go.Scatter(
        x=[label(t) for t in fill_bar], y=exit_price, mode="markers", name="exit",
        marker=dict(symbol="x", size=11, color=COLOUR, line=dict(color="black", width=1)),
        text=[f"out ({t.exit_reason}) @ {price:.2f} · net {t.net_c:+.2f} c · MAE {t.mae_c:+.2f} c"
              for t, price in zip(done.itertuples(), exit_price)],
        hoverinfo="text+x"), row=1, col=1)

    ctx = ctx.reindex(bars.index)
    figure.add_trace(go.Scatter(x=bars.index.map(label), y=ctx, mode="lines", name="ctx (fast gap)",
                                line=dict(color="#d29922", width=1.2)), row=2, col=1)
    figure.add_trace(go.Scatter(x=trades["entry_time"].map(label), y=trades["ctx"], mode="markers", name="ctx at signal",
                                marker=dict(color=COLOUR, size=7), hoverinfo="y+x"), row=2, col=1)

    # % to fair value while each trade is held: 1 - gap now / gap at the signal bar (0 = at entry, 1 = at fair value,
    # < 0 = gap widened against us, > 1 = past fair value). One line, broken between trades (None).
    x, y, text = [], [], []
    for t in trades.itertuples():
        signal_gap = gaps.loc[:t.entry_time].iloc[-2]                    # the bar before the entry bar
        held = gaps.loc[t.entry_time:(t.exit_time if pd.notna(t.exit_time) else gaps.index[-1])]
        held = held[held.index.isin(bars.index)]
        x += [label(i) for i in held.index] + [None]
        y += list(1 - held.values / signal_gap) + [None]
        text += [f"{t.side} #{t.entry_number} from {label(t.entry_time)}"] * len(held) + [None]
    figure.add_trace(go.Scatter(x=x, y=y, mode="lines", name="% to fair value (per trade)", text=text,
                                line=dict(color="#3fb950", width=1.2), hovertemplate="%{text}<br>%{y:.0%}<extra></extra>"),
                     row=2, col=1)

    figure.update_layout(title=f"Wheat 15m · anchored trades ({len(trades)}) · bar times UTC", template="plotly_dark",
                         xaxis_rangeslider_visible=False, height=900)
    figure.update_xaxes(type="category", nticks=20)
    figure.update_yaxes(title_text="cents/bu", row=1, col=1)
    figure.update_yaxes(title_text="ctx · to fair value", range=[-0.6, 1.3], row=2, col=1)
    path = LIVE_DIR / "wheat_trades.html"
    figure.write_html(path, include_plotlyjs=True)    # self-contained: opens offline
    return str(path)


if __name__ == "__main__":
    trades = ledger_trades()
    assert trades["entry_time"].is_monotonic_increasing and not trades.duplicated(["rule", "entry_time"]).any()
    assert (trades["mfe_c"].dropna() >= 0).all() and (trades["mae_c"].dropna() <= 0).all()
    print(trades.drop(columns=["rule", "sign"]).to_string())
    print(wheat_trades_chart())
