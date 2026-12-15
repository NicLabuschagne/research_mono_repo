"""
utilities.py
------------
Everyday helpers: data paths, loading / saving processed data, a frame summary,
an optional LSE price feed, and a few common transforms.
"""
import logging
import os
from typing import Any

import numpy as np
import pandas as pd
from pandas import DataFrame, Series

try:
    from lse import LSE           # optional data feed; everything else works without it
except ImportError:
    LSE = None
try:
    import akshare as ak          # optional: only the DCE curve loaders need it
except ImportError:
    ak = None

# ── Workspace paths ────────────────────────────────────────────────────────────

from core_quant.config import ROOT

logger = logging.getLogger("research")


def data_path(layer: str = "processed") -> dict[str, Any]:
    """
    Resolve <repo>/data/<layer> without hardcoding paths.

    Parameters
    ----------
    layer : 'raw' | 'processed'

    Returns
    -------
    dict with keys: path (Path), exists (bool)
    """
    path = ROOT / "data" / layer
    return {"path": path, "exists": path.exists()}


def save_processed(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """
    Save a DataFrame to data/processed/<name>.parquet.

    Returns
    -------
    dict with keys: path (Path), rows (int), size_mb (float)
    """
    directory = data_path("processed")["path"]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.parquet"
    df.to_parquet(path)
    return {
        "path": path,
        "rows": len(df),
        "size_mb": round(path.stat().st_size / 1e6, 2),
    }


def load_processed(name: str) -> dict[str, Any]:
    """
    Load data/processed/<name>.parquet.

    Returns
    -------
    dict with keys: df (DataFrame), path (Path), rows (int)
    """
    path = data_path("processed")["path"] / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No processed file: {path}")
    df = pd.read_parquet(path)
    return {"df": df, "path": path, "rows": len(df)}


# ── Frame inspection ───────────────────────────────────────────────────────────

def frame_summary(df: pd.DataFrame, n: int = 5) -> dict[str, Any]:
    """
    Structured snapshot of a DataFrame: shape, per-column diagnostics, index
    health, and head/tail samples.

    Parameters
    ----------
    df : DataFrame to inspect
    n  : rows to keep in the head/tail samples

    Returns
    -------
    dict with keys: shape (tuple), memory_mb (float), columns (DataFrame),
                    index (dict), head (DataFrame), tail (DataFrame)
    """
    columns = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "nulls": df.isna().sum(),
        "null_pct": (df.isna().mean() * 100).round(2),
        "nunique": df.nunique(),
    })

    numeric = df.select_dtypes("number")
    if not numeric.empty:
        columns = columns.join(pd.DataFrame({
            "min": numeric.min(),
            "mean": numeric.mean(),
            "max": numeric.max(),
        }))

    index: dict[str, Any] = {
        "type": type(df.index).__name__,
        "monotonic": bool(df.index.is_monotonic_increasing),
        "duplicates": int(df.index.duplicated().sum()),
    }
    if len(df.index):
        index["start"] = df.index[0]
        index["end"] = df.index[-1]
    if isinstance(df.index, pd.DatetimeIndex):
        index["tz"] = str(df.index.tz)
        steps = df.index.to_series().diff().dropna()
        if not steps.empty:
            # modal step is the bar size; anything longer is a gap in the series
            step = steps.mode().iloc[0]
            index["step"] = step
            index["gaps"] = int((steps > step).sum())

    return {
        "shape": df.shape,
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 2),
        "columns": columns,
        "index": index,
        "head": df.head(n),
        "tail": df.tail(n),
    }


### data series from LSE
# api key: from the environment, or the project's .env (core_quant.config.load_env)
from core_quant.config import load_env
load_env()
api_key = os.environ.get("LSE_API_KEY", "")
client = LSE(api_key=api_key) if (LSE is not None and api_key) else None


# load data series from LSE feed
def load_lse_data(client, asset: str, timeframe: str, limit):
    # load
    rows = client.candles(asset, timeframe, limit=limit, order="desc")
    # build df
    df = (pd.DataFrame(rows)
          .assign(timestamp=lambda df: pd.to_datetime(df["timestamp"]))
          .set_index("timestamp")
          .sort_index())
    return df


### Data Series from Akshare
OHLCV_FIELDS = ["datetime", "open", "high", "low", "close", "volume", "hold"]
# build func
def fetch_sina_ohlcv(symbols: dict[str, str], period: int = 30):
    if ak is None:
        raise ImportError("akshare is not installed")
    frames = []
    for sym, name in symbols.items():
        raw_df = ak.futures_zh_min_sina(symbol=sym, period=period)
        #raw_df["datetime"] = pd.to_datetime(raw_df["datetime"])
        #raw_df.set_index("datetime", inplace=True)
        raw_df = raw_df.assign(symbol=sym, name=name)
        frames.append(raw_df[["symbol", "name"] + OHLCV_FIELDS])
    return pd.concat(frames, ignore_index=True).sort_values(["datetime", "symbol"])


# Dce curve function
def build_dce_curve(products: list[str], years: range, months: list[int]) -> pd.DataFrame:
    import time
    if ak is None:                # otherwise every contract would be silently 'skipped'
        raise ImportError("akshare is not installed")
    all_contracts = []
    for prod in products:
        for year in years:
            for month in months:
                symbol = f"{prod}{year:02d}{month:02d}"
                try:
                    df = ak.futures_zh_daily_sina(symbol=symbol)
                    if df is not None and not df.empty:
                        df["symbol"] = symbol
                        df["product"] = prod
                        df["contract_yymm"] = f"20{year:02d}-{month:02d}"
                        all_contracts.append(df)
                except Exception as e:
                    print(f"Skipping {symbol}: {e}")

                time.sleep(0.3)

    if not all_contracts:
        return pd.DataFrame()

    panel_df = pd.concat(all_contracts, ignore_index=True)
    panel_df["date"] = pd.to_datetime(panel_df["date"])
    panel_df = panel_df.sort_values(["product", "date", "contract_yymm"])
    return panel_df

# DCE rolling curve function
def build_rolling_spread(panel_df: pd.DataFrame, product: str, value_col: str = "close") -> pd.DataFrame:
    """
    Build a ROLLING calendar spread for a single product.

    For each trading date, finds all available contracts for that product,
    sorts them by contract month (year then month), and takes the first 3.

    Formula: spread_3 = 2 * Month1 - Month2 - Month3
    where Month1, Month2, Month3 are the 3 nearest contracts by expiration.

    Returns a DataFrame with columns:
    - date, product
    - month1_contract, month2_contract, month3_contract: the contract identifiers
    - month1, month2, month3: prices of the three contracts
    - spread_3: the weighted spread value
    """
    sub = panel_df[panel_df["product"] == product].copy()

    result_rows = []

    # Group by date
    for date, date_group in sub.groupby("date"):
        if len(date_group) < 3:
            continue

        # Sort by contract_yymm to get chronological order
        sorted_contracts = date_group.sort_values("contract_yymm")

        # Take the first 3 contracts (nearest expirations)
        top3 = sorted_contracts.head(3)

        if len(top3) == 3:
            prices = top3[value_col].values
            m1, m2, m3 = prices[0], prices[1], prices[2]
            spread_3 = 2 * m1 - m2 - m3

            contracts = top3["contract_yymm"].values
            result_rows.append({
                "date": date,
                "product": product,
                "month1_contract": contracts[0],
                "month2_contract": contracts[1],
                "month3_contract": contracts[2],
                "month1": m1,
                "month2": m2,
                "month3": m3,
                "spread_3": spread_3
            })

    if not result_rows:
        return pd.DataFrame()

    result = pd.DataFrame(result_rows)
    result = result.sort_values("date").reset_index(drop=True)
    return result

# Build rolling spreads for ALL products and combine into one DataFrame
def dce_rolling_spread_all(products: list[str], panel_df: pd.DataFrame) -> DataFrame | Series:
    all_products = [products]
    all_rolling_spreads = []
    for prod in all_products:
        rs = build_rolling_spread(panel_df, product=prod)
        if not rs.empty:
            all_rolling_spreads.append(rs)
    combined_df = pd.concat(all_rolling_spreads, ignore_index=True)
    return combined_df


def build_oi_curve(panel_df: pd.DataFrame, n_slots: int = 3, price_col: str = "close") -> pd.DataFrame:
    """
    Continuous curve per product, front month rolled on open interest.

    month1 = the contract with the most open interest YESTERDAY (no lookahead), and it
    never rolls backwards. month2, month3 = the next listed contracts after month1.
    Prices are NOT back-adjusted: each slot is the real contract price on that day, so the
    spreads are true same-day curve spreads. For changes use the *_chg / *_ret columns,
    which compare a contract with itself and so never jump on a roll.
    """
    df = panel_df.sort_values(["product", "date"]).copy()
    df["expiry"] = pd.to_datetime(df["contract_yymm"])
    df["chg"] = df.groupby("product")[price_col].diff()
    df["ret"] = df.groupby("product")[price_col].pct_change()
    df["prev_hold"] = df.groupby("product")["hold"].shift(1)

    # 1) OI leader each day, judged on yesterday's OI
    leader = (df.dropna(subset=["prev_hold"])
                .sort_values("prev_hold")
                .groupby(["product", "date"]).tail(1)
                .set_index(["product", "date"])["expiry"]
                .sort_index())
    # 2) once rolled, never roll back to an older contract
    front_floor = leader.groupby(level="product").cummax().rename("front_floor")
    df = df.join(front_floor, on=["product", "date"])

    # 3) slot 1, 2, 3 = front contract and the next ones out the curve
    curve = df[df["expiry"] >= df["front_floor"]].sort_values(["product", "date", "expiry"])
    curve["slot"] = curve.groupby(["product", "date"]).cumcount() + 1
    curve = curve[curve["slot"] <= n_slots]

    wide = curve.pivot(index=["product", "date"], columns="slot", values=["symbol", price_col, "chg", "ret"])
    names = {"product": "_contract", price_col: "", "chg": "_chg", "ret": "_ret"}
    wide.columns = [f"month{slot}{names[field]}" for field, slot in wide.columns]
    # pivoting text and numbers together leaves every column as object; restore float dtypes
    wide = wide.reset_index().infer_objects()

    # spread level from real prices; its change compares each contract with itself, so no roll jumps
    wide["spread_3"] = 2 * wide["month1"] - wide["month2"] - wide["month3"]
    wide["spread_3_chg"] = 2 * wide["month1_chg"] - wide["month2_chg"] - wide["month3_chg"]
    wide["rolled"] = wide["month1_contract"] != wide.groupby("product")["month1_contract"].shift(1)

    keep = ["product", "date",
            "month1_contract", "month2_contract", "month3_contract",
            "month1", "month2", "month3", "spread_3",
            "spread_3_chg", "month1_ret", "rolled"]
    return wide[keep]



# ── Common transforms ──────────────────────────────────────────────────────────
def log_transform(df, cols=None):
    if cols is None:
        cols = []
    for col in cols:
        df[f"{col}_log_return"] = np.log(df[col]).diff()
    return df

# lags of series
def add_lags(
    df: pd.DataFrame,
    cols: str | list[str],
    n_lags: list[int] | None = None,
) -> pd.DataFrame:
    """
    Add `<col>_lag_<n>` columns for every (column, lag) pair.

    Returns a new frame; `df` is not modified.
    """
    if isinstance(cols, str):
        cols = [cols]
    n_lags = n_lags or []
    new_columns = {}
    for col_name in cols:
        for lag_value in n_lags:
            new_col_name = f"{col_name}_lag_{lag_value}"
            # bind loop vars as defaults so each lambda keeps its own pair
            new_columns[new_col_name] = (
                lambda df_inner, column=col_name, lag=lag_value: df_inner[column].shift(lag)
            )
    return df.assign(**new_columns)

# calculate sharpe ratio
def calculate_sharpe(
    df: pd.DataFrame,
    returns: str,
    periods_per_year: int = 252,
    risk_free: float = 0.0,
) -> dict[str, Any]:
    """
    Annualised Sharpe ratio for a column of per-period returns.

    Sharpe = mean(excess) / std(excess) * sqrt(periods_per_year), where excess
    subtracts the risk-free rate scaled down to the bar frequency.
    """
    series = df[returns].dropna()
    if series.empty:
        raise ValueError(f"Column '{returns}' has no non-null values")

    excess = series - (risk_free / periods_per_year)
    mean = float(excess.mean())
    std = float(excess.std())
    scale = np.sqrt(periods_per_year)

    return {
        "sharpe": float(mean / std * scale) if std > 0 else float("nan"),
        "mean_period": mean,
        "std_period": std,
        "ann_return": mean * periods_per_year,
        "ann_vol": std * scale,
        "n": int(series.size),
    }

# Overview of df
def df_report(df: pd.DataFrame) -> pd.DataFrame:
    print(df.info())
    print(df.index.min(), df.index.max())
    print(df.isnull().sum())
    print(df.describe())

# Resample price frequency
def resample(df: pd.DataFrame, horizon: str) -> pd.DataFrame:
    df = df.resample(horizon).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna()
    return df

# Add target horizons for multiple futures curves
horizons = [1, 2, 3, 4, 5]
def add_curve_targets(df: pd.DataFrame, col: str, horizons: list) -> pd.DataFrame:
    df = df.copy()
    for horizon in horizons:
        df[f"target_{horizon}_d"] = df.groupby("product")[col].shift(-horizon)
    return df

# Build cumulative ret targets
def add_cum_spread_targets(df: pd.DataFrame, col, range: range) -> pd.DataFrame:
    for h in range:
        df[f"cum_target_{h}_d"] = df.groupby("product")[col].transform(lambda s: s.rolling(h).sum().shift(-h))
    return df

# normalize signal
def z_score_multi_product(df: pd.DataFrame, signal_col: str, window: int):
    grouped = df.groupby(["product", "month1_contract"])[signal_col]
    rolling_mean = grouped.transform(lambda s: s.rolling(window).mean())
    rolling_std = grouped.transform(lambda s: s.rolling(window).std())
    df[f"{signal_col}_level_z"] = (df[signal_col] - rolling_mean) / rolling_std.replace(0, np.nan)
    return df