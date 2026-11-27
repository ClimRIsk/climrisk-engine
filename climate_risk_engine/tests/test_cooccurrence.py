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


# ── wiring: the site profile, the uncertainty ledger and the failure path ─────────────────────────────────────────────────────────────

def test_summary_reads_each_pair_and_never_calls_a_weak_pair_strong():
    sm = C.summary(_daily(7, link=0.6), boot=100)
    assert sm["status"] == "modelled" and sm["not_a_damage_result"] is True
    hw = sm["pairs"]["heat_rain"]
    assert hw["status"] == "assessed" and hw["reading"] in ("no clear dependence at this site", "rarely occur on the same day (fewer than chance)") or hw["reading"].startswith("too few")
    assert "damage" in " ".join(sm["limits"]).lower()


def test_pair_without_a_fair_definition_is_not_assessed_with_the_reason():
    d = _daily(8)
    d["daily"]["precipitation_sum"] = [0.0] * len(d["daily"]["time"])          # a place where it never rains: no heavy-rain extreme exists
    sm = C.summary(d, boot=50)
    assert sm["pairs"]["rain_wind"]["status"] == "not_assessed" and "reason" in sm["pairs"]["rain_wind"]
    assert "R" not in sm["pairs"]["rain_wind"]                                  # not assessed is never a number


def test_too_short_a_record_is_null_not_zero():
    d = _daily(9, years=(2000, 2010))
    sm = C.summary(d, boot=50)
    assert sm["status"] == "null" and "40" in sm["reason"] and sm["pairs"] == {}


def test_ledger_carries_compound_pairs_and_the_joint_damage_gap():
    from cri import uncertainty as U
    prof = {"compound": C.summary(_daily(10, link=0.6), boot=100)}
    ents = U.compound_dependence(prof)
    assert ents and all(e["kind"] == "structural" for e in ents)
    q = [e for e in ents if e["status"] == "quantified"]
    assert q and all(e["low"] <= e["central"] <= e["high"] for e in q)
    assert any("joint damage" in e["label"].lower() for e in U.build({}, [])["entries"] if e["status"] == "not_assessed")


def test_ledger_says_not_assessed_when_the_data_could_not_be_fetched():
    from cri import uncertainty as U
    ents = U.compound_dependence({"compound": {"status": "null", "reason": "the 1950-2025 ERA5 daily series could not be fetched: timeout", "pairs": {}}})
    assert len(ents) == 1 and ents[0]["status"] == "not_assessed" and "timeout" in ents[0]["reason"]
    assert U.compound_dependence({}) == []


def test_site_profile_survives_a_failed_fetch_and_marks_compound_null(monkeypatch):
    from cri import siteprofile as SP
    from cri.modellab import data as D

    def boom(*a, **k):
        raise RuntimeError("no network")
    monkeypatch.setattr(D, "archive", boom)
    c = SP.Ctx(13.08, 80.27, "T")
    out = SP._timed_compound(c)
    assert out["status"] == "null" and "no network" in out["reason"] and out["pairs"] == {}
