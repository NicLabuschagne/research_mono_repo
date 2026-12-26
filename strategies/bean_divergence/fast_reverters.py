"""
fast_reverters.py
-----------------
DIAGNOSTIC (no rule, no verdict): can the gaps that close FAST be told apart at the signal? With a slow fair value
(Kalman drift x 1/100) a close within 4 h is real price (+15 t each, ~30% of signals; fair_value_speed.py), slower
closes lose. Development only (Jan 2021 - Nov 2024).

    python -m strategies.bean_divergence.fast_reverters

Fixed before the run (trader + Claude, 2026-12-15):
  signals   SLOW gap (drift x 1/100) >= 1.5 x its spread ATR, re-arm at half, new session resets.
  label     FAST = the slow gap reaches 0 within 4 h (16 bars) of the signal close.
  trade     tradable view: spread (frozen hedge) from the next open, exit at the first close where the slow gap is at
            0 or after 4 h, no stop; net = gross - 2.32 t.
  features  (all known at the signal close)
     stretch     slow gap / spread ATR
     speed       slow gap change over the last hour / spread ATR (how fast it built)
     age         hours since the slow gap was under half the entry level
     yesterday   slow gap one trading day (92 bars) ago, in the signal's direction / spread ATR (old dislocation?)
     live gap    the LIVE-Kalman gap in the signal's direction / its spread ATR (does the fast model agree?)
     vol         spread ATR (busy vs quiet spread)
     session, driver (who opened the gap over the last hour, on the slow gap), day % (wrong end), hour
  1. each feature: FAST rate and net per trade by quartile / group.
  2. all together: logistic regression trained on one half, scored on the other (both ways): out-of-sample AUC, and
     net per trade of the top 20% / 30% predicted vs all. Useful = AUC clearly above 0.5 in BOTH directions and the
     top group's net clearly above the rest in both - then one rule is pre-registered for 2025.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from core_quant.config import ROOT
from strategies.bean_divergence.fair_value import TICK_CENTS, crush_gap, crush_hedge, half_label, load, session_label
from strategies.bean_divergence.spread_backtest import FULL_COST, HOUR, spread_atr_of
from strategies.bean_divergence.spread_themes import hours_building
from strategies.bean_divergence.triggers import day_position, gap_driver, gap_events
from strategies.crush_strategy.data_ingest import build_bars

SLOW, K, FAST_BARS, DAY_BARS = 0.01, 1.5, 4 * HOUR, 92
NUMERIC = ["stretch", "speed", "age", "yesterday", "live gap", "vol"]


def by_group(t: pd.DataFrame, by) -> pd.DataFrame:
    g = t.groupby(by, observed=True)
    return pd.DataFrame({"signals": g.size(), "FAST rate": g["fast"].mean(), "net/trade": g["net"].mean(),
                         "se": g["net"].std() / np.sqrt(g.size()),
                         "net 2021-22": t[t["half"] == "2021-22"].groupby(by, observed=True)["net"].mean(),
                         "net 2023-Nov24": t[t["half"] == "2023-Nov24"].groupby(by, observed=True)["net"].mean()})


def signal_rows(bars: pd.DataFrame, keep: np.ndarray) -> pd.DataFrame:
    """Every slow-gap signal on a bar where keep is True: label, 4 h-or-fair net, features at the signal."""
    r = load().research
    slow_hedge = crush_hedge(bars, True, r.bar_minutes, r.kalman_drift_per_15_minutes * SLOW)
    slow = crush_gap(bars, slow_hedge)
    live = crush_gap(bars, crush_hedge(bars, True, r.bar_minutes, r.kalman_drift_per_15_minutes))
    g, satr = slow.values, spread_atr_of(slow)
    lg, latr = live.values, spread_atr_of(live)
    lo = {leg: np.log(bars[f"{leg}_adj_open"].values) for leg in ("ZS", "ZM", "ZL")}
    lc = {leg: np.log(bars[f"{leg}_adj_close"].values) for leg in ("ZS", "ZM", "ZL")}
    close, sid = bars["ZS_adj_close"].values, bars["session_id"].values
    half, session = half_label(bars["trading_date"]), session_label(bars.index, bars["session_type"])
    pos, level = day_position(bars), K * satr
    chicago_hour = bars.index.tz_convert("America/Chicago").hour

    rows = []
    for b, side in gap_events(g, level, sid, r.rearm_share):
        if not keep[b] or np.isnan(satr[b]) or np.isnan(latr[b]) or b < DAY_BARS or b + 1 >= len(bars) or sid[b + 1] != sid[b]:
            continue
        e = b + 1
        end = min(e + FAST_BARS, len(bars))
        bm, bo = slow_hedge["beta_meal"].iloc[e], slow_hedge["beta_oil"].iloc[e]
        scale = bars["ZS_adj_open"].iloc[e] / TICK_CENTS
        pnl = -side * ((lc["ZS"][e:end] - lo["ZS"][e]) - bm * (lc["ZM"][e:end] - lo["ZM"][e])
                       - bo * (lc["ZL"][e:end] - lo["ZL"][e])) * scale
        cross = np.flatnonzero(side * g[e:end] <= 0)
        j = cross[0] if len(cross) else len(pnl) - 1
        rows.append({"bar": b, "half": half[b], "fast": len(cross) > 0, "net": pnl[j] - FULL_COST,
                     "stretch": side * g[b] / satr[b], "speed": side * (g[b] - g[b - HOUR]) / satr[b],
                     "age": hours_building(side * g, level, b), "yesterday": side * g[b - DAY_BARS] / satr[b],
                     "live gap": side * lg[b] / latr[b], "vol": satr[b], "session": session[b],
                     "driver": gap_driver(close, g, b, side, HOUR),
                     "wrong end": (pos[b] if side > 0 else 1 - pos[b]) <= 0.2,
                     "hour": chicago_hour[b]})
    t = pd.DataFrame(rows)
    t["age"] = t["age"].fillna(t["age"].max())
    return t


if __name__ == "__main__":
    cfg = load()
    bars = build_bars(ROOT / cfg.data_path, cfg.research.bar_minutes)
    dev = ((bars["trading_date"] >= pd.Timestamp(cfg.split.development_start))
           & (bars["trading_date"] < pd.Timestamp(cfg.split.holdout_start))).values
    t = signal_rows(bars, dev)
    pd.set_option("display.width", 220)
    print(f"{len(t)} development signals (slow gap >= {K} spread ATR); FAST (slow fair within 4 h) {t['fast'].mean():.0%}; "
          f"exit at fair or 4 h: net {t['net'].mean():+.2f} t (FAST {t.loc[t['fast'], 'net'].mean():+.2f}, "
          f"others {t.loc[~t['fast'], 'net'].mean():+.2f})\n")

    print("1. medians, FAST vs the rest:")
    print(t.groupby("fast")[NUMERIC].median().round(2).to_string(), "\n")
    for f in NUMERIC:
        print(f"--- {f} quartile")
        print(by_group(t, pd.qcut(t[f], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"], duplicates="drop")).round(2).to_string(), "\n")
    for f in ["session", "driver", "wrong end"]:
        print(f"--- {f}")
        print(by_group(t, f).round(2).to_string(), "\n")

    print("2. all features together, logistic regression, trained on one half and scored on the other:")
    X = pd.get_dummies(t[NUMERIC + ["session", "driver", "wrong end"]], columns=["session", "driver"], drop_first=True).astype(float)
    for train_h, test_h in [("2021-22", "2023-Nov24"), ("2023-Nov24", "2021-22")]:
        tr, te = (t["half"] == train_h).values, (t["half"] == test_h).values
        scaler = StandardScaler().fit(X[tr])
        model = LogisticRegression(max_iter=1000).fit(scaler.transform(X[tr]), t.loc[tr, "fast"])
        p = model.predict_proba(scaler.transform(X[te]))[:, 1]
        test = t[te].assign(p=p)
        auc = roc_auc_score(test["fast"], p)
        line = {f"top {q:.0%}": test.loc[test["p"] >= np.quantile(p, 1 - q), "net"].mean() for q in (0.2, 0.3)}
        line["bottom 70%"] = test.loc[test["p"] < np.quantile(p, 0.7), "net"].mean()
        fast_top = test.loc[test["p"] >= np.quantile(p, 0.7), "fast"].mean()
        print(f"   train {train_h} -> test {test_h}: AUC {auc:.3f}; FAST rate top 30% {fast_top:.0%} vs all {test['fast'].mean():.0%}; "
              f"net/trade all {test['net'].mean():+.2f}, " + ", ".join(f"{k} {v:+.2f}" for k, v in line.items()))
        coefs = pd.Series(model.coef_[0], index=X.columns).sort_values()
        print("      weights (standardised, + = more likely FAST):", ", ".join(f"{k} {v:+.2f}" for k, v in coefs.items()))
