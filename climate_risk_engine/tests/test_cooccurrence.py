"""The co-occurrence estimator must say 1 when two extremes are independent (even if both are seasonal) and well above 1 when they are tied together."""
import datetime as dt

import numpy as np

from cri.modellab import cooccurrence as C


def _daily(seed, link=0.0, seasonal=False, years=(1950, 2025)):
    """Synthetic Open-Meteo-style daily record. `link` ties the gust to the temperature extreme; `seasonal` makes both seasonal without linking them."""
    rng = np.random.default_rng(seed)
    days = [dt.date(years[0], 1, 1) + dt.timedelta(days=i) for i in range((dt.date(years[1], 12, 31) - dt.date(years[0], 1, 1)).days + 1)]
    n = len(days)
    doy = np.array([d.timetuple().tm_yday for d in days])
    season = np.cos(2 * np.pi * (doy - 200) / 365.25) if seasonal else np.zeros(n)
    z = rng.standard_normal(n)
    tmax = 25 + 8 * season + 3 * z
    w = rng.standard_normal(n)
    gust = 40 + 6 * season + 5 * (link * z + np.sqrt(1 - link ** 2) * w)
    pr = np.where(rng.random(n) < 0.35, rng.gamma(0.7, 8.0, n), 0.0)
    return {"daily": {"time": [d.isoformat() for d in days], "temperature_2m_max": tmax.tolist(), "precipitation_sum": pr.tolist(), "wind_gusts_10m_max": gust.tolist()}}


def _heat_gust(d, boot=300):
    s = C.load(d)
    ev = C.events(s)
    C.PAIRS["_t"] = ("heat", "gust", "test")
    try:
        return C.pair_stats(s, ev, "_t", boot=boot)
    finally:
        del C.PAIRS["_t"]


def test_independent_series_give_R_near_one_and_interval_covers_one():
    # one record has about 70 joint days by chance, so a single R wanders by +-15 %; average several records to test for bias
    sts = [_heat_gust(_daily(sd), boot=150) for sd in (10, 11, 12, 13)]
    assert 0.88 < float(np.mean([s["R"] for s in sts])) < 1.12
    assert all(s["ci95"][0] <= 1.0 <= s["ci95"][1] for s in sts)


def test_shared_season_alone_is_not_counted_as_dependence():
    # a threshold fixed per calendar month gave a mean R of about 1.2 here; the +-15-day seasonal threshold must not
    sts = [_heat_gust(_daily(sd, seasonal=True), boot=100) for sd in (30, 31, 32, 33, 34, 35)]
    assert float(np.mean([s["R"] for s in sts])) < 1.15


def test_linked_series_give_R_well_above_one_and_interval_excludes_one():
    st = _heat_gust(_daily(3, link=0.6))
    assert st["R"] > 2.0
    assert st["ci95"][0] > 1.0


def test_negative_control_returns_near_one_for_a_linked_pair():
    d = _daily(4, link=0.6)
    s = C.load(d); ev = C.events(s)
    C.PAIRS["_t"] = ("heat", "gust", "test")
    try:
        ctl = C.shift_control(s, ev, "_t")
    finally:
        del C.PAIRS["_t"]
    assert 0.7 < ctl["mean"] < 1.3


def test_change_reports_both_halves():
    s = C.load(_daily(5, link=0.5)); ev = C.events(s)
    C.PAIRS["_t"] = ("heat", "gust", "test")
    try:
        ch = C.change(s, ev, "_t", boot=200)
    finally:
        del C.PAIRS["_t"]
    assert ch["R_early"] > 1.5 and ch["R_late"] > 1.5
    assert ch["early_years"][1] < ch["late_years"][0]
