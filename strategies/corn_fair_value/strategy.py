"""
strategy.py
-----------
Corn fair value from wheat and soybeans (Kalman), for the terminal: an estimated corn price, and a trade only if the
gap to it turns out to predict corn.

Step 1 (this file so far): the bars. Reuses the wheat-corn loader, so the roll handling is the one already checked
there: wheat and corn are the unadjusted front month, cut into SEGMENTS at every session that may follow a roll
(wheat FND-10..FND+3, corn's exact switches); returns never cross a cut. Soybeans are the crush build's roll-free
per-bar returns (Jul 2020 - Dec 2025), sampled at our bar ends.

    python -m strategies.corn_fair_value.strategy      # data check: coverage, cuts, alignment
"""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from core_quant.config import GateConfig, SplitConfig, ValidationConfig, load_config
from strategies.wheat_corn_lag import strategy as wheat_corn

STRATEGY_DIR = Path(__file__).parent


@dataclass(frozen=True)
class StrategyConfig:
    cost_ticks: float = 1.4               # round trip in corn ticks (0.25 c), a stress: keep it out of the grid


@dataclass(frozen=True)
class Config:
    split: SplitConfig
    strategy: StrategyConfig
    validation: ValidationConfig
    gates: GateConfig


def load(path: Path = STRATEGY_DIR / "config.yaml") -> Config:
    return load_config(path, Config)


def load_bars(cfg: Config, include_holdout: bool = False) -> pd.DataFrame:
    """Wheat, corn and soybean bars from the wheat-corn loader, cut to OUR split (holdout dropped by default)."""
    source = replace(wheat_corn.load(), split=cfg.split)
    bars = wheat_corn.load_bars(source, include_holdout=include_holdout)
    end = pd.Timestamp(cfg.split.holdout_end, tz="UTC")
    return bars[bars.index < end]                      # soybeans stop in Dec 2025: nothing after the holdout


def make_evaluator(cfg: Config):
    """Step 4 (entry triggers). Not built yet."""
    raise NotImplementedError("entry triggers come after the Kalman tuning and the IC")


def data_check(bars: pd.DataFrame) -> None:
    """Coverage of each leg, where the cuts are, and whether the three series are aligned in time."""
    print(f"bars {bars.index[0]:%Y-%m-%d %H:%M} .. {bars.index[-1]:%Y-%m-%d %H:%M}: {len(bars):,} bars, "
          f"{bars['session'].nunique():,} sessions, {bars['segment'].nunique()} segments (roll cuts)")
    for leg in ["ret_c", "ret_w", "ret_s"]:
        missing = bars[leg].isna()
        print(f"  {leg}: {missing.mean():.1%} missing ({missing.sum():,} bars)")
    all_three = bars[["ret_c", "ret_w", "ret_s"]].notna().all(axis=1)
    print(f"  all three present: {all_three.mean():.1%}")

    # missing beans by year: a hole in the crush build would show here
    print("\nbeans missing by year:")
    print(bars["ret_s"].isna().groupby(bars.index.year).mean().map("{:.1%}".format).to_string())

    # alignment: same-bar correlation should be the peak; a peak at +-1 bar = a timestamp off by one bar
    print("\ncorn's correlation with each factor, factor shifted by -1 / 0 / +1 bars:")
    for factor in ["ret_w", "ret_s"]:
        cells = [f"{lag:+d}: {bars['ret_c'].corr(bars[factor].shift(lag)):+.3f}" for lag in [-1, 0, 1]]
        print(f"  {factor}   " + "   ".join(cells))

    # the factors overlap: how much of beans is already in wheat (if near 1, the Kalman cannot tell them apart)
    print(f"\ncorr(wheat, beans) per bar {bars['ret_w'].corr(bars['ret_s']):+.3f}")

    # largest single-bar corn returns: a missed roll would show as a 2-4% jump at a session open
    biggest = bars["ret_c"].abs().nlargest(5)
    print("\nlargest corn bar returns (a missed roll = big jump at a session's first bar):")
    for time in biggest.index:
        first_bar = bars["session"].loc[time] != bars["session"].shift().loc[time]
        print(f"  {time:%Y-%m-%d %H:%M}  {bars['ret_c'].loc[time] * 100:+.2f}%  session's first bar: {first_bar}")


if __name__ == "__main__":
    cfg = load()
    bars = load_bars(cfg)
    assert bars.index[-1] < pd.Timestamp(cfg.split.holdout_start, tz="UTC"), "holdout bars loaded"
    data_check(bars)
