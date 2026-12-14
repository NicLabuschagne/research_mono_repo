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

It fetches fresh data from LSE and re-reads everything every POLL_MINUTES. The only write is "l" (my log).
Keys: r refresh · l log decision · t equity curve · 1-7 tabs · q quit
"""
from collections import defaultdict

import pandas as pd
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.theme import Theme
from textual.widgets import DataTable, Footer, Markdown, OptionList, Sparkline, Static, TabbedContent, TabPane

from core_quant.terminal.cards import SignalCard, bucket
from strategies.wheat_corn_lag.live import engine

POLL_MINUTES = 5
GREEN, RED, WARN, MUTED = "#00d75f", "#ff433d", "#ffff00", "#9a9a9a"
AMBER, BAR = "#ffa028", "#7a1f00"          # labels / headers, and the market header bar

BLOOMBERG = Theme(
    name="desk", dark=True, primary=AMBER, secondary=AMBER, accent=AMBER, foreground="#ffffff",
    background="#000000", surface="#000000", panel="#1c1c1c", success=GREEN, warning=WARN, error=RED,
    variables={"footer-background": "#1c1c1c", "footer-description-foreground": AMBER, "scrollbar": "#3a3a3a", "scrollbar-background": "#000000", "scrollbar": "#3a3a3a", "scrollbar-background": "#000000",
               "footer-key-foreground": "#000000", "footer-key-background": "#ffd700",
               "block-cursor-foreground": "#000000", "block-cursor-background": AMBER})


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


def detail_producers() -> list:
    """Each entry returns a list of StrategyDetail (Trade Blotter / Performance tabs)."""
    from strategies.wheat_corn_lag.live.cards import wheat_details
    return [wheat_details]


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
    if column.endswith("(c)") and isinstance(value, (int, float)):
        return signed(value, "{:+.1f}")
    if column == "Gap %ile":                              # a 0..1 share, shown as on the Markets grid
        return f"{value * 100:.0f}"
    if isinstance(value, float):
        return f"{value:.0%}" if column in ("Win Rate", "Exits at Fair Value") else f"{value:.2f}"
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


def ratio_text(card: SignalCard) -> str:
    """|gap| / need: bold when big enough to act on."""
    if card.ratio is None:
        return f"[{MUTED}]-[/]"
    return f"[b {GREEN if card.ratio >= 1 else 'white'}]{card.ratio:.2f}x[/]" if card.ratio >= 1 else f"{card.ratio:.2f}x"


def level_text(price, ticks) -> str:
    return f"[{MUTED}]-[/]" if price is None or pd.isna(price) else f"{price:.2f} ({ticks:.0f})"


def row(card: SignalCard, first: str) -> tuple:
    return (first, card.instrument, card.line.capitalize(), fmt(card.price, "{:.2f}"), fmt(card.fair_value, "{:.2f}"),
            signed(card.gap, "{:+.2f}"), signed(card.gap_ticks, "{:+.0f}"), fmt(card.need_ticks, "{:.0f}"),
            ratio_text(card), context_text(card.context), context_text(card.vol_context), signal_text(card),
            level_text(card.stop_price, card.stop_ticks or 0), level_text(card.target_price, card.target_ticks or 0),
            card.as_of[5:16] if len(card.as_of) >= 16 else card.as_of, card.note)


COLUMNS = ("Strategy", "Instrument", "Model", "Last", "Fair Value", "Rich/Cheap", "Ticks", "Need", "Ratio", "20d %ile",
           "Vol %ile", "Signal", "Stop (t)", "Target (t)", "As Of (UTC)", "Comment")
NUMBERS = {"Last", "Fair Value", "Rich/Cheap", "Ticks", "Need", "Ratio", "20d %ile", "Vol %ile", "Stop (t)", "Target (t)"}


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
    #status { height: 1; padding: 0 1; color: $text-muted; }
    Screen { overflow: hidden; }
    TabbedContent, ContentSwitcher, TabPane { height: 1fr; }
    Screen { overflow: hidden; }
    TabbedContent, ContentSwitcher, TabPane { height: 1fr; }
    Tabs { height: 1; background: #7a1f00; }
    Tab { color: $primary; }
    Tab.-active { background: $primary; color: #000000; text-style: bold; }
    Underline { display: none; }
    TabPane { padding: 0; }
    .group { border: solid #5a5a5a; border-title-color: $primary; height: auto; padding: 0; margin: 0; }
    DataTable { height: auto; }
    DataTable:focus { background-tint: transparent; }
    DataTable > .datatable--header { background: $panel; color: $primary; }
    DataTable > .datatable--even-row { background: #101010; }
    .lines { height: auto; padding: 0 1; }
    Sparkline { height: 4; margin: 0 1; }
    #dialog { width: 80; height: 8; border: solid $primary; background: #000000; padding: 1; }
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

    def compose(self) -> ComposeResult:
        yield Static("Loading signals ...", id="status")
        with TabbedContent(initial="markets"):
            with TabPane("1) Markets", id="markets"):
                yield VerticalScroll(id="markets_body")
            with TabPane("2) Strategies", id="strategies"):
                yield VerticalScroll(id="strategies_body")
            with TabPane("3) Trade Blotter", id="history"):
                yield VerticalScroll(id="history_body")
            with TabPane("4) Performance", id="tearsheet"):
                yield VerticalScroll(id="tearsheet_body")
            with TabPane("5) Decision Journal", id="mylog"):
                yield DataTable(id="mylog_table", zebra_stripes=True, cursor_type="none")
            with TabPane("6) Charts", id="charts"):
                yield OptionList(*chart_producers(), id="chart_list")
            with TabPane("7) Research Notes", id="notes"):
                with VerticalScroll():
                    yield Markdown(notes_text(), id="notes_md")
        yield Footer(show_command_palette=False)

    def on_mount(self) -> None:
        self.register_theme(BLOOMBERG)
        self.theme = BLOOMBERG.name
        self.action_refresh()
        self.set_interval(POLL_MINUTES * 60, self.action_refresh)

    def action_refresh(self) -> None:
        if not self.polling:
            self.polling = True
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
        cards, details, errors = [], [], []
        for produce, into in [(p, cards) for p in producers()] + [(p, details) for p in detail_producers()]:
            try:
                into += produce()
            except Exception as error:                  # one broken strategy must not blank the screen
                errors.append(f"{produce.__name__}: {error}")
        self.call_from_thread(self.show, cards, errors, details)

    async def show(self, cards: list[SignalCard], errors: list[str], details: list | None = None) -> None:
        await self.show_details(details or [])
        await self.query_one("#notes_md", Markdown).update(notes_text())
        self.show_log()
        now = pd.Timestamp.now(tz="UTC")
        problems = f"   [{RED}]{' · '.join(errors)}[/]" if errors else ""
        if self.polling:
            status = f"[{WARN}]● UPDATING[/]  LSE market data"
        elif self.last_poll_error:
            status = f"[{RED}]● DATA ERROR: {self.last_poll_error}[/]"
        else:
            status = f"[{GREEN}]● DATA OK[/]  Refresh every {POLL_MINUTES} min"
        self.query_one("#status", Static).update(f"[b {AMBER}]COMMODITY RV MONITOR[/]  │  {status}  │  {len(cards)} signals  │  Last update {now:%H:%M} UTC{problems}")
        by_market, by_strategy = defaultdict(list), defaultdict(list)
        for card in cards:
            by_market[card.market].append(card)
            by_strategy[card.strategy].append(card)
        await self.launchpad(by_market)
        await self.fill("#strategies_body", by_strategy, first=lambda c: c.market, lines=True)

    async def launchpad(self, by_market: dict) -> None:
        """Markets: ONE dense grid, a header row per market, one row per signal (like a Bloomberg monitor)."""
        body = self.query_one("#markets_body", VerticalScroll)
        await body.remove_children()
        # no cell padding (the spaces are in the text instead), so the market bar has no gaps between columns
        table = DataTable(zebra_stripes=False, cursor_type="none", cell_padding=0)
        fill_table(table, COLUMNS, [], NUMBERS, pad=" ")
        for market, group in by_market.items():
            # justify="left" makes the text, and so its background, fill the whole cell
            bar = [f" {market.upper()} "] + [" "] * (len(COLUMNS) - 1)
            table.add_row(*[Text(text, style=f"bold white on {BAR}", justify="left") for text in bar])
            for card in group:
                values = row(card, f"[{AMBER}]{card.strategy}[/]")
                table.add_row(*[Text.from_markup(f" {value} ", justify="right" if column in NUMBERS else "left")
                                for column, value in zip(COLUMNS, values)])
        await body.mount(table)

    async def fill(self, body_id: str, groups: dict, first, lines: bool) -> None:
        body = self.query_one(body_id, VerticalScroll)
        await body.remove_children()
        for name, group in groups.items():
            table = DataTable(zebra_stripes=True, cursor_type="none")
            fill_table(table, ("Market", *COLUMNS[1:]), [row(card, f"[{AMBER}]{first(card)}[/]") for card in group], NUMBERS)
            children = [table]
            if lines:
                extra = {key: value for card in group for key, value in card.extra.items()}
                if extra:
                    children.append(Static("\n".join(f"[{AMBER}]{key}:[/] {value}" for key, value in extra.items()), classes="lines"))
            panel = VerticalScroll(*children, classes="group")
            panel.border_title = name.upper()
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
            panel.border_title = f"{d.strategy.upper()} · {len(d.history_rows)} Trades"
            await history.mount(panel)

            sheet = DataTable(cursor_type="none")
            fill_table(sheet, ["Metric", "Forward", "Expected"],
                       [[f"[{AMBER}]{measure}[/]", cell(measure, value), cell(measure, expected)]
                        for measure, value, expected in d.tearsheet], {"Forward", "Expected"})
            equity = d.equity or [0.0]
            children = [sheet, Static(f"[{AMBER}]Equity Curve[/]  {len(d.equity)} closed trades  │  Cumulative net {cell('Net (c)', equity[-1])} c"
                                      + ("  │  Press T for chart" if d.chart else ""), classes="lines"),
                        Sparkline(equity)]
            panel = VerticalScroll(*children, classes="group")
            panel.border_title = d.strategy.upper()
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
    Terminal().run()
