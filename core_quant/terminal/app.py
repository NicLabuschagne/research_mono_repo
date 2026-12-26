"""
app.py
------
Commodity RV monitor: every strategy's signal cards on one screen, grouped two ways.

    python -m core_quant.terminal.app

  Markets [1]     one grid, a header row per market (launchpad): every signal on that market, its gap, context, signal
  Strategies [2]  one panel per strategy: the same cards plus that strategy's own lines (positions, forward results)
  Trade Blotter [3]  each strategy's trades       Performance [4]  forward vs expectation + equity
  Decision Journal [5]  what I would do (shared with the old wheat dashboard's log)
  Research Notes [7]  each strategy's notes file (markdown, re-read on refresh)
  Charts [6]      pick a chart, Enter opens it in the browser (candles + every anchored ledger entry / exit)

It fetches fresh data from LSE and re-reads everything every POLL_MINUTES. Writes: "l" (my log) and the bean
forward ledger (strategies/bean_divergence/forward_ledger, append-only) on each refresh.
Keys: r refresh · l log decision · t equity curve · 1-7 tabs · q quit
"""
from collections import defaultdict

import pandas as pd
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.theme import Theme
from textual.widgets import DataTable, Footer, Markdown, OptionList, Sparkline, Static, TabbedContent, TabPane

from core_quant.terminal.cards import SignalCard, bucket, risk_metrics
from strategies.wheat_corn_lag.live import engine

POLL_MINUTES = 5
FAST_SECONDS = 60                                  # cards built from local files only (no market-data fetch)
BAR_MINUTES, BAR_SETTLE_SECONDS = 15, 30           # fetch again this long after every 15-min close (LSE has the bar)
STALE_MINUTES = 30                                 # a Timestamp this many TRADING minutes old is shown red
# grid look (Deephaven-like): charcoal panels, grey headers, white numbers, green / red only where it means something
GREEN, RED, WARN, MUTED = "#9fde6f", "#f95d84", "#fcd65c", "#929192"
ACCENT, TEXT, BG, PANEL, HEADER, LINE = "#5ccfe6", "#e8e8e6", "#1a171a", "#211e21", "#2d2a2e", "#3d3a3e"

GRID = Theme(
    name="grid", dark=True, primary=ACCENT, secondary=ACCENT, accent=ACCENT, foreground=TEXT,
    background=BG, surface=BG, panel=HEADER, success=GREEN, warning=WARN, error=RED,
    variables={"footer-background": PANEL, "footer-description-foreground": MUTED, "scrollbar": LINE,
               "scrollbar-background": BG, "footer-key-foreground": ACCENT, "footer-key-background": PANEL,
               "block-cursor-foreground": BG, "block-cursor-background": ACCENT})


def curve_placeholders() -> list[SignalCard]:
    """shortcut: rows only, no model - replace with the curve research's own cards once it has a signal."""
    return [SignalCard(market, "Curve Structure", "-", None, None, None, 0.25, None, "in development", "-",
                       instrument=spread, note="Research in progress")
            for market, spread in [("Wheat", "ZW calendar"), ("Beans", "ZS calendar"), ("Corn", "ZC calendar")]]


def producers() -> list:
    """Each entry returns a list of cards. Add a strategy here."""
    from strategies.bean_divergence.triggers import bean_cards
    from strategies.wheat_corn_lag.live.cards import wheat_cards
    return [wheat_cards, bean_cards, curve_placeholders]


def bar_closed_since(last_fetch: pd.Timestamp, now: pd.Timestamp) -> bool:
    """True when a 15-min bar closed (plus BAR_SETTLE_SECONDS) after the last fetch started."""
    settled = (now - pd.Timedelta(seconds=BAR_SETTLE_SECONDS)).floor(f"{BAR_MINUTES}min") + pd.Timedelta(seconds=BAR_SETTLE_SECONDS)
    return last_fetch < settled <= now


def fast_producers() -> list:
    """Card producers cheap enough to re-run every FAST_SECONDS: they read local files only (beans: the NinjaTrader
    export, ~1 s). Wheat stays on the POLL_MINUTES cycle (it fetches from LSE)."""
    from strategies.bean_divergence.triggers import bean_cards
    return [bean_cards]


def detail_producers() -> list:
    """Each entry returns a list of StrategyDetail (Trade Blotter / Performance tabs)."""
    from strategies.bean_divergence.ledger import bean_details
    from strategies.wheat_corn_lag.live.cards import wheat_details
    return [wheat_details, bean_details]


def chart_producers() -> dict:
    """Charts tab: name -> function that writes an HTML chart and returns its path. Add a chart here."""
    from strategies.wheat_corn_lag.live.charts import wheat_trades_chart
    return {"Wheat 15-Minute · Wheat/Corn RV Trades": wheat_trades_chart}


def notes_text() -> str:
    """Notes tab: each strategy's notes file, one after another. Add a file here."""
    from strategies.wheat_corn_lag.live.engine import STRATEGY_DIR
    files = [STRATEGY_DIR / "live" / "notes.md"]
    return "\n\n---\n\n".join(f.read_text(encoding="utf-8") for f in files if f.exists()) or "no notes yet"


def journal():
    """(read rows, write one entry). shortcut: one shared log, the wheat-corn file; give it its own file when a
    second strategy needs logging."""
    from strategies.wheat_corn_lag.live.cards import log_action, my_log
    return my_log, log_action


def cell(column: str, value) -> str:
    """A Trade Blotter / Performance value: '-' if missing, columns ending in '(c)' signed and coloured, floats to 2 dp."""
    if value is None or (isinstance(value, float) and pd.isna(value)) or value == "":
        return f"[{MUTED}]-[/]"
    if column.endswith(("(c)", "(t)")) and isinstance(value, (int, float)):
        return signed(value, "{:+.1f}")
    if column == "Gap %ile":                              # a 0..1 share, shown as on the Markets grid
        return f"{value * 100:.0f}"
    if isinstance(value, float):
        if column == "Net $":
            return signed(value, "{:+,.0f}")
        return f"{value:.0%}" if column in ("Win Rate", "Exits at Fair Value") else f"{value:,.2f}"
    return str(value)


def fmt(value, pattern: str) -> str:
    return f"[{MUTED}]-[/]" if value is None or pd.isna(value) else pattern.format(value)


def signal_text(card: SignalCard) -> str:
    if card.signal in ("LONG", "SHORT"):                  # fired: a filled cell, so it stands out on the grid
        return f"[b black on {GREEN if card.signal == 'LONG' else RED}] {card.signal} [/]"
    if card.signal.startswith("holding"):                  # in a position, no new signal: coloured text, no fill
        return f"[b {GREEN if 'LONG' in card.signal else RED}]{card.signal.upper()}[/]"
    return f"[{MUTED if card.signal == 'flat' else WARN}]{card.signal.upper()}[/]"


def signed(value, pattern: str) -> str:
    """The gap in its direction's colour: green above fair value, red below."""
    if value is None or pd.isna(value):
        return f"[{MUTED}]-[/]"
    return f"[{GREEN if value > 0 else RED if value < 0 else MUTED}]{pattern.format(value)}[/]"


def context_text(share: float | None) -> str:
    """A 0..1 percentile as '97 D10', coloured by how stretched it is."""
    if share is None or pd.isna(share):
        return f"[{MUTED}]-[/]"
    colour = RED if share >= 0.95 else WARN if share >= 0.80 else MUTED
    return f"[{colour}]{share * 100:.0f} {bucket(share * 100)}[/]"


def day_text(day_pct: float | None) -> str:
    """Price in today's range in the signal's direction; red at the wrong end (<= 20: the products drove the gap)."""
    if day_pct is None or pd.isna(day_pct):
        return f"[{MUTED}]-[/]"
    return f"[{RED}]{day_pct:.0f}[/]" if day_pct <= 20 else f"{day_pct:.0f}"


def driver_text(driver: str | None) -> str:
    """Crush-led gaps (the lagging-leg setup) in green; the rest plain."""
    if not driver or driver == "-":
        return f"[{MUTED}]-[/]"
    return f"[b {GREEN}]{driver}[/]" if driver == "Crush" else driver


def ratio_text(card: SignalCard) -> str:
    """|gap| / need: bold when big enough to act on."""
    if card.ratio is None:
        return f"[{MUTED}]-[/]"
    return f"[b {GREEN if card.ratio >= 1 else 'white'}]{card.ratio:.2f}x[/]" if card.ratio >= 1 else f"{card.ratio:.2f}x"


def level_text(price, ticks) -> str:
    return f"[{MUTED}]-[/]" if price is None or pd.isna(price) else f"{price:.2f} ({ticks:.0f})"


def grain_open(t: pd.DatetimeIndex) -> pd.Series:
    """CBOT grain hours, Chicago time: Sun-Fri 19:00 - 07:45 next morning, Mon-Fri 08:30 - 13:20.
    shortcut: exchange holidays count as open, so a card can turn red on a holiday; add a holiday list if it bothers."""
    ct = t.tz_convert("America/Chicago")
    minute, day = ct.hour * 60 + ct.minute, ct.dayofweek                       # Monday = 0, Sunday = 6
    evening = (minute >= 19 * 60) & ((day <= 3) | (day == 6))                  # Sun-Thu evenings
    night = (minute < 7 * 60 + 45) & (day <= 4)                                # Mon-Fri early mornings
    day_session = (minute >= 8 * 60 + 30) & (minute < 13 * 60 + 20) & (day <= 4)
    return pd.Series(evening | night | day_session, index=t)


def is_stale(as_of: pd.Timestamp, now: pd.Timestamp) -> bool:
    """More than STALE_MINUTES of market-open time since the last bar (a closed market or weekend does not count)."""
    if now - as_of > pd.Timedelta(days=4):                                     # any 4 days contain trading hours
        return True
    return int(grain_open(pd.date_range(as_of, now, freq="1min", inclusive="right")).sum()) > STALE_MINUTES


def as_of_text(as_of: str) -> str:
    """MM-DD HH:MM, red when stale (so a frozen feed, e.g. NinjaTrader closed, is obvious without a comment)."""
    try:
        old = is_stale(pd.Timestamp(as_of, tz="UTC"), pd.Timestamp.now(tz="UTC"))
    except ValueError:
        return f"[{MUTED}]{as_of}[/]"
    return f"[{RED if old else MUTED}]{as_of[5:16]}[/]"


def row(card: SignalCard, first: str) -> tuple:
    return (first, card.instrument, fmt(card.price, "{:.2f}"), fmt(card.fair_value, "{:.2f}"),
            signed(card.gap_ticks, "{:+.0f}"), fmt(card.need_ticks, "{:.0f}"),
            ratio_text(card), context_text(card.context), context_text(card.vol_context), day_text(card.day_pct),
            driver_text(card.driver),
            signal_text(card),
            level_text(card.stop_price, card.stop_ticks or 0), level_text(card.target_price, card.target_ticks or 0),
            fmt(card.spread_stop_ticks, "{:.1f}"), as_of_text(card.as_of))


COLUMNS = ("Strategy", "Instrument", "Last", "Model", "Ticks", "Need", "Ratio", "20d %ile",
           "Vol %ile", "Day %", "Driver", "Signal", "Stop (t)", "Target (t)", "Spr Stop (t)", "Timestamp")
NUMBERS = {"Last", "Model", "Ticks", "Need", "Ratio", "20d %ile", "Vol %ile", "Day %", "Stop (t)", "Target (t)", "Spr Stop (t)"}


def fill_table(table: DataTable, columns, rows: list, numbers: set, pad: str = "") -> None:
    """Add the columns and rows, with the columns named in numbers right-aligned (header too)."""
    def aligned(column, value):
        value = f"{pad}{value}{pad}"
        return Text.from_markup(value, justify="right") if column in numbers else value
    table.add_columns(*[aligned(column, column) for column in columns])
    for values in rows:
        table.add_row(*[aligned(column, value) for column, value in zip(columns, values)])


class Terminal(App):
    TITLE = "Commodity RV Monitor"
    CSS = """
    Screen { overflow: hidden; background: $background; }
    #status { height: 1; padding: 0 1; background: #211e21; color: #929192; }
    TabbedContent, ContentSwitcher, TabPane { height: 1fr; }
    Tabs { height: 2; background: #211e21; }
    Tab { color: #929192; padding: 0 2; }
    Tab:hover { color: #e8e8e6; }
    Tab.-active { color: #e8e8e6; text-style: bold; }
    Underline > .underline--bar { color: $primary; background: #3d3a3e; }
    TabPane { padding: 0 1; }
    .group { border: round #3d3a3e; border-title-color: #929192; border-title-style: bold; background: #211e21;
             height: auto; padding: 0; margin: 1 0 0 0; }
    .row { height: auto; }
    .row > .group { width: 1fr; margin-right: 1; }
    DataTable { height: auto; background: #211e21; }
    DataTable:focus { background-tint: transparent; }
    DataTable > .datatable--header { background: #2d2a2e; color: #929192; text-style: none; }
    DataTable > .datatable--even-row { background: #1d1a1d; }
    DataTable > .datatable--odd-row { background: #211e21; }
    .lines { height: auto; padding: 0 1; color: #929192; }
    Sparkline { height: 4; margin: 0 1 1 1; }
    Sparkline > .sparkline--max-color { color: #9fde6f; }
    Sparkline > .sparkline--min-color { color: #3d3a3e; }
    #dialog { width: 80; height: 8; border: round $primary; background: #211e21; padding: 1; }
    LogAction { align: center middle; }
    """
    BINDINGS = [Binding("r", "refresh", "Refresh"), Binding("l", "log_action", "Log Decision"),
                Binding("t", "open_chart", "Equity Curve"), Binding("1", "tab('markets')", "Markets", show=False),
                Binding("2", "tab('strategies')", "Strategies", show=False), Binding("3", "tab('history')", "Blotter", show=False),
                Binding("4", "tab('tearsheet')", "Performance", show=False), Binding("5", "tab('mylog')", "Journal", show=False),
                Binding("6", "tab('charts')", "Charts", show=False), Binding("7", "tab('notes')", "Notes", show=False),
                Binding("q", "quit", "Quit")]

    def __init__(self):
        super().__init__()
        self.charts: list[str] = []
        self.polling = False
        self.last_poll_error: str | None = None
        self.last_fetch = pd.Timestamp.now(tz="UTC")
        self.card_sets: dict[str, list] = {}           # producer name -> its cards (kept in first-load order)
        self.card_errors: dict[str, str] = {}
        self.details: list = []
        self.detail_errors: list[str] = []

    def compose(self) -> ComposeResult:
        yield Static("Loading signals ...", id="status")
        with TabbedContent(initial="markets"):
            with TabPane("Markets", id="markets"):
                yield VerticalScroll(id="markets_body")
            with TabPane("Strategies", id="strategies"):
                yield VerticalScroll(id="strategies_body")
            with TabPane("Trade Blotter", id="history"):
                yield VerticalScroll(id="history_body")
            with TabPane("Performance", id="tearsheet"):
                yield VerticalScroll(id="tearsheet_body")
            with TabPane("Decision Journal", id="mylog"):
                yield DataTable(id="mylog_table", zebra_stripes=True, cursor_type="none")
            with TabPane("Charts", id="charts"):
                yield OptionList(*chart_producers(), id="chart_list")
            with TabPane("Research Notes", id="notes"):
                with VerticalScroll():
                    yield Markdown(notes_text(), id="notes_md")
        yield Footer(show_command_palette=False)

    def on_mount(self) -> None:
        self.register_theme(GRID)
        self.theme = GRID.name
        self.action_refresh()
        self.set_interval(POLL_MINUTES * 60, self.action_refresh)
        self.set_interval(FAST_SECONDS, self.quick_refresh)

    def quick_refresh(self) -> None:
        """Every FAST_SECONDS: a full fetch if a 15-min bar has closed since the last one (wheat then lags the close by
        about a minute, not up to POLL_MINUTES + 15); otherwise re-run the fast card producers only."""
        if bar_closed_since(self.last_fetch, pd.Timestamp.now(tz="UTC")):
            self.action_refresh()
        elif self.card_sets and not self.polling:
            self.run_worker(self.quick, thread=True, exclusive=True, group="quick")

    def quick(self) -> None:
        self.collect(fast_producers())
        self.call_from_thread(self.show, *self.current(), None)

    def action_refresh(self) -> None:
        if not self.polling:
            self.polling = True
            self.last_fetch = pd.Timestamp.now(tz="UTC")
            self.query_one("#status", Static).update(f"[{WARN}]● UPDATING[/]  LSE market data")
            self.run_worker(self.poll, thread=True, exclusive=True)

    def poll(self) -> None:
        """Fetch fresh bars from LSE, then re-read all signal cards."""
        error = None
        try:
            engine.update(fetch_new=True)
        except Exception as exc:
            error = str(exc)
            engine.append_events([f"POLL FAILED: {error}"])
        finally:
            self.polling = False
            self.last_poll_error = error
        self.load()

    def load(self) -> None:
        self.collect(producers())
        details, self.detail_errors = [], []
        for produce in detail_producers():
            try:
                details += produce()
            except Exception as error:                  # one broken strategy must not blank the screen
                self.detail_errors.append(f"{produce.__name__}: {error}")
        self.details = details
        self.call_from_thread(self.show, *self.current(), details)

    def collect(self, card_producers: list) -> None:
        """Run card producers, keeping each one's latest cards (or its error) under its name."""
        for produce in card_producers:
            name = produce.__name__
            try:
                self.card_sets[name] = produce()
                self.card_errors.pop(name, None)
            except Exception as error:                  # one broken strategy must not blank the screen
                self.card_errors[name] = f"{name}: {error}"

    def current(self) -> tuple[list, list]:
        cards = [card for group in self.card_sets.values() for card in group]
        return cards, list(self.card_errors.values()) + self.detail_errors

    async def show(self, cards: list[SignalCard], errors: list[str], details: list | None = None) -> None:
        if details is not None:                         # None = a quick card refresh: leave the other tabs alone
            await self.show_details(details)
            await self.query_one("#notes_md", Markdown).update(notes_text())
            self.show_log()
        now = pd.Timestamp.now(tz="UTC")
        problems = f"   [{RED}]{' · '.join(errors)}[/]" if errors else ""
        if self.polling:
            status = f"[{WARN}]● UPDATING[/]  LSE market data"
        elif self.last_poll_error:
            status = f"[{RED}]● DATA ERROR: {self.last_poll_error}[/]"
        else:
            status = f"[{GREEN}]●[/] [{MUTED}]live · beans every {FAST_SECONDS // 60} min, data every {POLL_MINUTES} min[/]"
        self.query_one("#status", Static).update(f"[b {TEXT}]Commodity RV Monitor[/]   {status}   [{MUTED}]{len(cards)} signals · updated {now:%H:%M} UTC[/]{problems}")
        by_market, by_strategy = defaultdict(list), defaultdict(list)
        for card in cards:
            by_market[card.market].append(card)
            by_strategy[card.strategy].append(card)
        await self.launchpad(by_market)
        await self.fill("#strategies_body", by_strategy, first=lambda c: c.market)

    async def launchpad(self, by_market: dict) -> None:
        """Markets: ONE dense grid, a header row per market, one row per signal (like a Bloomberg monitor)."""
        body = self.query_one("#markets_body", VerticalScroll)
        await body.remove_children()
        # no cell padding (the spaces are in the text instead), so the market bar has no gaps between columns
        table = DataTable(zebra_stripes=False, cursor_type="none", cell_padding=0)
        fill_table(table, COLUMNS, [], NUMBERS, pad=" ")
        for market, group in by_market.items():
            # justify="left" makes the text, and so its background, fill the whole cell
            bar = [f" {market} "] + [" "] * (len(COLUMNS) - 1)
            table.add_row(*[Text(text, style=f"bold {ACCENT} on {HEADER}", justify="left") for text in bar])
            for card in group:
                values = row(card, card.strategy)
                table.add_row(*[Text.from_markup(f" {value} ", justify="right" if column in NUMBERS else "left")
                                for column, value in zip(COLUMNS, values)])
        await body.mount(table)

    async def fill(self, body_id: str, groups: dict, first) -> None:
        body = self.query_one(body_id, VerticalScroll)
        await body.remove_children()
        for name, group in groups.items():
            table = DataTable(zebra_stripes=True, cursor_type="none")
            fill_table(table, ("Market", *COLUMNS[1:]), [row(card, first(card)) for card in group], NUMBERS)
            panel = VerticalScroll(table, classes="group")
            panel.border_title = name
            await body.mount(panel)

    async def show_details(self, details: list) -> None:
        """Trade Blotter: each strategy's trades. Performance: forward vs expectation, plus its equity as a sparkline."""
        history, tearsheet = self.query_one("#history_body", VerticalScroll), self.query_one("#tearsheet_body", VerticalScroll)
        await history.remove_children()
        await tearsheet.remove_children()
        self.charts = [d.chart for d in details if d.chart]
        for d in details:
            table = DataTable(zebra_stripes=True, cursor_type="none")
            numbers = {column for i, column in enumerate(d.history_columns)
                       if any(isinstance(values[i], (int, float)) for values in d.history_rows)}
            fill_table(table, d.history_columns, [[cell(column, value) for column, value in zip(d.history_columns, values)]
                                                  for values in d.history_rows], numbers)
            if not d.history_rows:
                table.add_row(f"[{MUTED}]No trades[/]", *[""] * (len(d.history_columns) - 1))
            panel = VerticalScroll(table, classes="group")
            panel.border_title = f"{d.strategy} · {len(d.history_rows)} trades"
            await history.mount(panel)

            sheet = DataTable(cursor_type="none", zebra_stripes=True)
            fill_table(sheet, ["Metric", "Forward", "Expected"],
                       [[measure, cell(measure, value), cell(measure, expected)]
                        for measure, value, expected in d.tearsheet], {"Forward", "Expected"})
            risk = DataTable(cursor_type="none", zebra_stripes=True)
            fill_table(risk, ["Risk / Return", "Forward"], [[measure, cell(measure, value)] for measure, value in risk_metrics(d.closed, d.unit)],
                       {"Forward"})
            left, right = VerticalScroll(sheet, classes="group"), VerticalScroll(risk, classes="group")
            left.border_title, right.border_title = "vs expectation", "risk / return · realised at exit, daily"
            equity = d.equity or [0.0]
            curve = VerticalScroll(Static(f"{len(d.equity)} closed trades · cumulative {cell(f'Net ({d.unit})', equity[-1])} {d.unit}"
                                          + (" · T opens the chart" if d.chart else ""), classes="lines"),
                                   Sparkline(equity), classes="group")
            curve.border_title = "equity"
            panel = VerticalScroll(Horizontal(left, right, classes="row"), curve, classes="group")
            panel.border_title = d.strategy
            await tearsheet.mount(panel)

    def show_log(self) -> None:
        table = self.query_one("#mylog_table", DataTable)
        if not table.columns:
            table.add_columns("Time (UTC)", "Wheat", "Z-Score", "Open Positions", "Decision")
        table.clear()
        try:
            rows = journal()[0]()
        except Exception as error:
            rows = [[f"[{RED}]Journal unavailable: {error}[/]", None, None, None, ""]]
        for values in rows:
            table.add_row(*[cell(column, value) for column, value in zip(["t", "wheat", "z", "open", "text"], values)])
        if not rows:
            table.add_row(f"[{MUTED}]No entries. Press L to log a decision.[/]", "", "", "", "")

    def action_log_action(self) -> None:
        from strategies.wheat_corn_lag.live.dashboard import LogAction        # the old dashboard's input box

        def save(text: str) -> None:
            if text:
                journal()[1](text)
                self.show_log()
                self.action_tab("mylog")
        self.push_screen(LogAction(), save)

    def action_open_chart(self) -> None:
        import os
        for path in self.charts:
            if os.path.exists(path):
                os.startfile(path)                       # Windows: the default image viewer
                return

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        name = str(event.option.prompt)
        self.query_one("#status", Static).update(f"[{WARN}]● LOADING[/]  {name}")
        self.run_worker(lambda: self.open_html(name), thread=True)

    def open_html(self, name: str) -> None:
        """Build the chart off the UI thread, then open it in the default browser."""
        import os
        try:
            os.startfile(chart_producers()[name]())          # Windows: the default app for .html
            message = f"[{GREEN}]● OPENED[/]  {name}"
        except Exception as error:
            message = f"[{RED}]● CHART ERROR: {error}[/]"
        self.call_from_thread(self.query_one("#status", Static).update, message)

    def action_tab(self, tab: str) -> None:
        self.query_one(TabbedContent).active = tab


if __name__ == "__main__":
    # self-check of the stale rule (Chicago times): open minutes count, breaks / nights / weekends do not
    ct = lambda text: pd.Timestamp(text, tz="America/Chicago").tz_convert("UTC")
    # self-check of the bar-close fetch: fetched 15:14:42, the 15:15 bar settles 15:15:30 -> fetch at 15:15:42, not before
    u = lambda text: pd.Timestamp(f"2026-12-15 {text}", tz="UTC")
    assert not bar_closed_since(u("15:14:42"), u("15:15:20")) and bar_closed_since(u("15:14:42"), u("15:15:42"))
    assert not bar_closed_since(u("15:15:42"), u("15:16:42"))                    # already fetched after that close
    assert not is_stale(ct("2026-12-15 10:00"), ct("2026-12-15 10:25")) and is_stale(ct("2026-12-15 10:00"), ct("2026-12-15 10:35"))
    assert not is_stale(ct("2026-12-15 13:19"), ct("2026-12-15 18:59")) and is_stale(ct("2026-12-15 13:19"), ct("2026-12-15 19:45"))
    assert not is_stale(ct("2026-12-18 13:19"), ct("2026-12-20 18:00")) and is_stale(ct("2026-12-18 13:19"), ct("2026-12-20 19:40"))
    Terminal().run()
