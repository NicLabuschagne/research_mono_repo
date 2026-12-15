"""
stationarity_study.py
---------------------
Enter only once the gap has stopped moving (trader, from other researchers: "ensure stationarity, use
autocorrelation"). The 15-min signal ARMS the trade; the entry waits, on the 1-minute gap, until the spread is
stationary again. Replayed on 1-minute data (entry_study.run_from: stop before target, stops 1 tick worse, 1 tick
round-trip cost, no time stop; stop / target ticks from the signal bar, measured from the actual fill).

    python -m strategies.bean_divergence.stationarity_study

Fixed BEFORE the run (trader + Claude, 2026-12-15):
  BASE      market at the first minute after the signal bar (the ledger's entry).
  WAIT15    after arming, enter at the next minute's open once the gap has made no new extreme (in the signal's
            direction) for 15 minutes.
  STAT30 / STAT60   after arming, enter at the next minute's open at the first minute close where, over the last W
            (30 / 60) minutes of the SAME session: (1) ADF regression d(gap)_t = a + b gap_(t-1): t-stat of b < -2.86
            (5%: the gap is mean-reverting around its level, not trending), AND (2) lag-1 autocorrelation of d(gap)
            <= 0 (no momentum left in the spread).
  All waiting variants: the gap must still be >= 0.75 x the entry level on the signal's side when they enter; if it
  falls below that first (it reverted without us) or the session ends, NO TRADE (= 0). The signal minute itself
  counts (if the gap is already stationary at the close, the entry is the same as BASE).
PASS (per variant, development Jan 2021 - Nov 2024): the mean per-SIGNAL difference vs BASE is > 0 in BOTH halves and
t >= 2.0. 2024-12-02..2025-12-16 (where BASE lost) is reported in the same run, whatever the verdict.
"""
import numpy as np
import pandas as pd

from core_quant.config import ROOT
from strategies.bean_divergence.entry_study import minute_bars, run_from
from strategies.bean_divergence.fair_value import TICK_CENTS, crush_hedge, half_label, load
from strategies.bean_divergence.ledger import signal_table
from strategies.bean_divergence.triggers import gap_events
from strategies.crush_strategy.data_ingest import build_bars

GIVE_UP_SHARE, ADF_CRITICAL, WAIT_MINUTES = 0.75, -2.86, 15


def rolling_adf_and_ac(gap: pd.Series, session: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Per minute, over the last `window` minutes: ADF t-stat of b in d(gap) = a + b gap(-1), and the lag-1
    autocorrelation of d(gap). NaN when the window reaches into an earlier session."""
    x, y = gap.shift(1), gap.diff()
    roll = lambda s: s.rolling(window, min_periods=window)
    sxx = roll(x).var(ddof=0) * window
    syy = roll(y).var(ddof=0) * window
    sxy = roll(x).cov(y, ddof=0) * window
    b = sxy / sxx
    ssr = (syy - b * sxy).clip(lower=1e-12)
    t = b / np.sqrt(ssr / (window - 2) / sxx)
    ac = roll(y).corr(y.shift(1))
    same = pd.Series(session).shift(window).values == session            # the whole window in this session
    return np.where(same, t.values, np.nan), np.where(same, ac.values, np.nan)


if __name__ == "__main__":
    # self-check: a random walk is not "stationary" by the ADF most of the time; white noise around a level is
    rng = np.random.default_rng(0)
    walk, noise = pd.Series(np.cumsum(rng.normal(size=3000))), pd.Series(rng.normal(size=3000))
    t_walk, _ = rolling_adf_and_ac(walk, np.ones(3000), 60)
    t_noise, ac_noise = rolling_adf_and_ac(noise, np.ones(3000), 60)
    assert np.nanmean(t_walk < ADF_CRITICAL) < 0.15 and np.nanmean(t_noise < ADF_CRITICAL) > 0.9
    assert np.nanmean(ac_noise <= 0) > 0.8                                # differenced white noise: ac about -0.5

    cfg = load()
    r = cfg.research
    bars = build_bars(ROOT / cfg.data_path, r.bar_minutes)               # whole file: development + 2025
    card = signal_table(bars)
    hedge = crush_hedge(bars, True, r.bar_minutes, r.kalman_drift_per_15_minutes)
    minutes = minute_bars(ROOT / cfg.data_path)
    mo, mh, ml, mc = (minutes[f"ZS_adj_{k}"].values for k in ("open", "high", "low", "close"))
    msid = minutes["session_id"].values
    k = np.minimum(bars.index.searchsorted(minutes.index, side="left"), len(bars) - 1)
    hk = hedge.iloc[k]
    fair = hk["alpha"].values + hk["beta_meal"].values * np.log(minutes["ZM_adj_close"].values) \
        + hk["beta_oil"].values * np.log(minutes["ZL_adj_close"].values)
    mgap = pd.Series((np.log(mc) - fair) * mc / TICK_CENTS, index=minutes.index)
    stats = {w: rolling_adf_and_ac(mgap, msid, w) for w in (30, 60)}
    g = mgap.values

    dev = ((bars["trading_date"] >= pd.Timestamp(cfg.split.development_start))
           & (bars["trading_date"] < pd.Timestamp(cfg.split.holdout_start))).values
    late = (bars["trading_date"] >= pd.Timestamp(cfg.split.holdout_start)).values
    period = np.where(dev, half_label(bars["trading_date"]), np.where(late, "2025", ""))
    first_after = minutes.index.searchsorted(bars.index, side="right")
    sid = bars["session_id"].values

    def entry_minute(variant: str, b: int, side: int) -> int | None:
        """The minute whose CLOSE triggers the entry (entry = the next minute's open), or None (no trade)."""
        m_sig = first_after[b] - 1                                       # the signal bar's last minute
        end = m_sig
        while end + 1 < len(g) and msid[end + 1] == msid[m_sig]:
            end += 1
        path = side * g[m_sig:end]                                       # gap in the signal's direction, + = dislocated
        alive = path >= GIVE_UP_SHARE * card["entry_level"].iloc[b]
        dead = np.flatnonzero(~alive)
        last = dead[0] if len(dead) else len(path)                       # waiting stops when the gap gives up
        if variant == "WAIT15":
            peak_at = np.maximum.accumulate(np.where(path == np.maximum.accumulate(path), np.arange(len(path)), 0))
            ok = (np.arange(len(path)) - peak_at) >= WAIT_MINUTES
        else:
            t_adf, ac = stats[int(variant[4:])]
            ok = (t_adf[m_sig:end] < ADF_CRITICAL) & (ac[m_sig:end] <= 0)
        hit = np.flatnonzero(ok[:last])
        return m_sig + int(hit[0]) if len(hit) else None

    rows = []
    for b, side in gap_events(card["gap"].values, card["entry_level"].values, sid, r.rearm_share):
        if not period[b] or np.isnan(card["atr"].iloc[b]) or b + 1 >= len(bars) or sid[b + 1] != sid[b]:
            continue
        st, tt = card["stop_ticks"].iloc[b], card["target_ticks"].iloc[b]
        m0 = first_after[b]
        row = {"period": period[b], "BASE": run_from(mo, mh, ml, m0, mo[m0], side, st, tt, r.cost_ticks, False)}
        for v in ["WAIT15", "STAT30", "STAT60"]:
            m = entry_minute(v, b, side)
            row[f"{v} filled"] = m is not None
            row[f"{v} wait"] = np.nan if m is None else m - (m0 - 1)
            row[v] = 0.0 if m is None else run_from(mo, mh, ml, m + 1, mo[m + 1], side, st, tt, r.cost_ticks, False)
        rows.append(row)
    t = pd.DataFrame(rows).dropna(subset=["BASE", "WAIT15", "STAT30", "STAT60"])
    devt = t[t["period"] != "2025"]
    print(f"signals: development {len(devt)}, 2025 {int((t['period'] == '2025').sum())}; BASE dev {devt['BASE'].mean():+.2f} t\n")

    for v in ["WAIT15", "STAT30", "STAT60"]:
        d = devt[v] - devt["BASE"]
        halves = {h: round(part[v].mean() - part["BASE"].mean(), 2) for h, part in devt.groupby("period")}
        tstat = d.mean() / d.std() * np.sqrt(len(d))
        ok = all(x > 0 for x in halves.values()) and tstat >= 2.0
        filled = devt[f"{v} filled"]
        print(f"{v}: development fills {filled.mean():.0%}, median wait {devt.loc[filled, f'{v} wait'].median():.0f} min; "
              f"net per FILLED trade {devt.loc[filled, v].mean():+.2f} t (BASE on them {devt.loc[filled, 'BASE'].mean():+.2f}); "
              f"BASE on the skipped {devt.loc[~filled, 'BASE'].mean():+.2f}")
        print(f"   per signal {devt[v].mean():+.2f} vs BASE {devt['BASE'].mean():+.2f}: difference {d.mean():+.2f} (t {tstat:.2f}), "
              f"by half {halves} -> {'PASS' if ok else 'FAIL'}")
    print("\n--- 2024-12..2025-12, reported whatever the verdict (per signal, net per filled trade, fill rate)")
    late_t = t[t["period"] == "2025"]
    print(pd.DataFrame({v: {"per signal": late_t[v].mean(),
                            "per filled trade": late_t[v].mean() if v == "BASE" else late_t.loc[late_t[f'{v} filled'], v].mean(),
                            "fills": 1.0 if v == "BASE" else late_t[f"{v} filled"].mean(), "total t": late_t[v].sum()}
                        for v in ["BASE", "WAIT15", "STAT30", "STAT60"]}).T.round(2).to_string())
