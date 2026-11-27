"""Do two extremes occur on the same day more often than chance? An empirical co-occurrence study on ERA5 daily data.

Method (all choices are stated in docs/COMPOUND_COOCCURRENCE.md):
  * an extreme is a day above (or below) the site's own threshold for that time of year (percentile of a +-15-day window around the calendar day), so a seasonal link (both extremes happen in summer) is not counted as dependence; a threshold fixed per month left a slope inside the month that inflated R by about 20 % on synthetic seasonal data, which the tests now guard against;
  * R = observed joint days / joint days expected if the two extremes were independent within each calendar month, E = sum over months of A_m * B_m / N_m;
  * R = 1 means no dependence, R > 1 means the pair occurs together more than chance, R < 1 less;
  * the confidence interval resamples whole years (block bootstrap), because extremes cluster in time;
  * a negative control shifts one series by whole multiples of four years (the calendar stays aligned, the real weather does not): R must come back near 1.

This measures same-day statistical dependence of reanalysis extremes. It is not a damage result and says nothing about loss.
"""
from __future__ import annotations

import datetime as dt
from typing import Callable, Dict, List, Optional

import numpy as np

VARS = "temperature_2m_max,precipitation_sum,wind_gusts_10m_max"
WET_MM = 1.0                                                    # a wet day, for the heavy-rain threshold
WINDOW = 15                                                     # days either side of the calendar day used to set its threshold
SHIFT_YEARS = (4, 8, 12, 16)                                    # negative control: whole four-year shifts keep leap days aligned

PAIRS = {
    "heat_drought": ("heat", "dry30", "tmax above its seasonal 95th percentile and 30-day rain at or below its seasonal 10th percentile"),
    "rain_wind": ("heavy_rain", "gust", "daily rain above the 95th percentile of wet days and gust above its seasonal 95th percentile"),
    "heat_rain": ("heat", "heavy_rain", "tmax above its seasonal 95th percentile and daily rain above the 95th percentile of wet days"),
    "rain_wet_antecedent": ("heavy_rain", "wet7", "heavy-rain day after a wet previous 7 days (above the seasonal 75th percentile): partly mechanical, rain persists"),
}


def load(d: dict) -> dict:
    """Open-Meteo archive response -> numpy arrays on a complete daily calendar. Missing values stay NaN; they are never filled."""
    dl = d["daily"]
    t = np.array([dt.date.fromisoformat(x) for x in dl["time"]])
    f = lambda k: np.array([np.nan if v is None else float(v) for v in dl[k]])
    return {"year": np.array([x.year for x in t]), "month": np.array([x.month for x in t]), "doy": np.array([x.timetuple().tm_yday for x in t]),
            "tmax": f("temperature_2m_max"), "pr": f("precipitation_sum"), "gust": f("wind_gusts_10m_max")}


def _trailing(x: np.ndarray, n: int, include_today: bool) -> np.ndarray:
    out = np.full(x.shape, np.nan)
    c = np.nancumsum(np.where(np.isnan(x), 0.0, x))
    bad = np.cumsum(np.isnan(x))
    for i in range(n, len(x)):
        j = i + 1 if include_today else i
        lo = j - n
        if bad[j - 1] - (bad[lo - 1] if lo > 0 else 0) == 0:
            out[i] = c[j - 1] - (c[lo - 1] if lo > 0 else 0.0)
    return out


def events(s: dict) -> Dict[str, np.ndarray]:
    """Boolean event series per extreme, with NaN-carrying days and unusable calendar months set to False and masked out of every count."""
    m, pr = s["month"], s["pr"]
    ev: Dict[str, np.ndarray] = {}
    valid: Dict[str, np.ndarray] = {}

    doy = s["doy"]

    def monthly(x, q, above=True, wet_only=False):
        """Threshold per calendar day from a +-WINDOW-day window around it (a month-wide threshold leaves a seasonal slope inside the month that looks like dependence)."""
        ev_ = np.zeros(len(x), bool); ok = np.zeros(len(x), bool)
        good = ~np.isnan(x)
        for d0 in range(1, 367):
            dist = np.abs(doy - d0); dist = np.minimum(dist, 366 - dist)
            win = dist <= WINDOW
            base = win & good & ((x >= WET_MM) if wet_only else True)
            sel = (doy == d0) & good
            if base.sum() < 60 or not sel.any():                 # too little to define an extreme for this day at this place
                continue
            thr = np.quantile(x[base], q)
            ev_[sel] = (x[sel] > thr) if above else (x[sel] <= thr)
            ok[sel] = True
        return ev_, ok

    ev["heat"], valid["heat"] = monthly(s["tmax"], 0.95)
    ev["gust"], valid["gust"] = monthly(s["gust"], 0.95)
    hr, ok = monthly(np.where(np.isnan(pr), np.nan, pr), 0.95, wet_only=True)
    ev["heavy_rain"] = hr & (pr >= WET_MM); valid["heavy_rain"] = ok
    d30 = _trailing(pr, 30, True)
    ev["dry30"], valid["dry30"] = monthly(d30, 0.10, above=False)
    w7 = _trailing(pr, 7, False)
    ev["wet7"], valid["wet7"] = monthly(w7, 0.75)
    # a "10th percentile" month in which most days tie at zero rain is not an extreme: drop months where the event is the normal state
    for k in ("dry30",):
        for mm in range(1, 13):
            sel = (m == mm) & valid[k]
            if sel.any() and ev[k][sel].mean() > 0.25:
                valid[k][sel] = False
                ev[k][sel] = False
    ev["_valid"] = valid                                          # type: ignore[assignment]
    return ev


def _tab(year, month, a, b, ok, years):
    """Per (year, month) counts: days, A, B, AB. Only days where both events are defined count."""
    Y = len(years)
    N = np.zeros((Y, 12)); A = np.zeros((Y, 12)); B = np.zeros((Y, 12)); AB = np.zeros((Y, 12))
    yi = {y: i for i, y in enumerate(years)}
    idx = np.array([yi[y] for y in year])
    np.add.at(N, (idx[ok], month[ok] - 1), 1)
    np.add.at(A, (idx[ok & a], month[ok & a] - 1), 1)
    np.add.at(B, (idx[ok & b], month[ok & b] - 1), 1)
    np.add.at(AB, (idx[ok & a & b], month[ok & a & b] - 1), 1)
    return N, A, B, AB


def _ratio(N, A, B, AB):
    n, a, b, ab = N.sum(0), A.sum(0), B.sum(0), AB.sum(0)
    use = n > 0
    E = float(np.sum(a[use] * b[use] / n[use]))
    O = float(ab.sum())
    return (O / E if E > 0 else float("nan")), O, E


def pair_stats(s: dict, ev: dict, pair: str, years: Optional[List[int]] = None, boot: int = 1000, seed: int = 7) -> dict:
    ka, kb, _ = PAIRS[pair]
    a, b = ev[ka], ev[kb]
    ok = ev["_valid"][ka] & ev["_valid"][kb]
    all_years = sorted(set(s["year"].tolist()))
    yrs = years or all_years
    sel = np.isin(s["year"], yrs)
    N, A, B, AB = _tab(s["year"][sel], s["month"][sel], a[sel], b[sel], ok[sel], yrs)
    R, O, E = _ratio(N, A, B, AB)
    rng = np.random.default_rng(seed)
    Rs = []
    for _ in range(boot):
        k = rng.integers(0, len(yrs), len(yrs))
        r, _, e = _ratio(N[k], A[k], B[k], AB[k])
        if e > 0 and np.isfinite(r):
            Rs.append(r)
    lo, hi = (float(np.quantile(Rs, 0.025)), float(np.quantile(Rs, 0.975))) if len(Rs) > 50 else (None, None)
    n_a, n_b = float(A.sum()), float(B.sum())
    return {"pair": pair, "R": None if not np.isfinite(R) else round(R, 3), "ci95": [None if lo is None else round(lo, 3), None if hi is None else round(hi, 3)],
            "joint_days": int(O), "expected_if_independent": round(E, 1), "days_A": int(n_a), "days_B": int(n_b), "days_counted": int(N.sum()),
            "years": [yrs[0], yrs[-1]], "p_B_given_A": None if n_a == 0 else round(O / n_a, 4), "p_B": None if N.sum() == 0 else round(n_b / N.sum(), 4)}


def shift_control(s: dict, ev: dict, pair: str, boot: int = 300) -> dict:
    """Negative control: move the second event series by whole four-year multiples. Any R far from 1 here is a method artefact, not weather."""
    ka, kb, _ = PAIRS[pair]
    out = []
    for k in SHIFT_YEARS:
        sh = k * 1461 // 4
        ev2 = dict(ev); ev2["_valid"] = dict(ev["_valid"])
        ev2[kb] = np.roll(ev[kb], sh)
        ev2["_valid"][kb] = np.roll(ev["_valid"][kb], sh)
        st = pair_stats(s, ev2, pair, boot=boot)
        if st["R"] is not None:
            out.append(st["R"])
    return {"R_shifted": out, "mean": None if not out else round(float(np.mean(out)), 3)}


def change(s: dict, ev: dict, pair: str, boot: int = 1000, seed: int = 11) -> dict:
    """Same pair in the first and second half of the record, with a bootstrap interval for the difference in R."""
    yrs = sorted(set(s["year"].tolist()))
    h = len(yrs) // 2
    e, l = yrs[:h], yrs[h:]
    ka, kb, _ = PAIRS[pair]
    ok = ev["_valid"][ka] & ev["_valid"][kb]
    tabs = {}
    for nm, yy in (("early", e), ("late", l)):
        sel = np.isin(s["year"], yy)
        tabs[nm] = _tab(s["year"][sel], s["month"][sel], ev[ka][sel], ev[kb][sel], ok[sel], yy)
    Re = _ratio(*tabs["early"]); Rl = _ratio(*tabs["late"])
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(boot):
        parts = []
        for nm in ("early", "late"):
            T = tabs[nm]; k = rng.integers(0, T[0].shape[0], T[0].shape[0])
            parts.append(_ratio(*[x[k] for x in T])[0])
        if all(np.isfinite(parts)):
            diffs.append(parts[1] - parts[0])
    lo, hi = (float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))) if len(diffs) > 50 else (None, None)
    dec = lambda yy: len(yy) / 10.0
    return {"early_years": [e[0], e[-1]], "late_years": [l[0], l[-1]], "R_early": None if not np.isfinite(Re[0]) else round(Re[0], 3), "R_late": None if not np.isfinite(Rl[0]) else round(Rl[0], 3),
            "R_diff_late_minus_early": None if lo is None else round(Rl[0] - Re[0], 3), "R_diff_ci95": [None if lo is None else round(lo, 3), None if hi is None else round(hi, 3)],
            "joint_days_per_decade_early": round(Re[1] / dec(e), 2), "joint_days_per_decade_late": round(Rl[1] / dec(l), 2)}


def run_site(d: dict, boot: int = 1000) -> dict:
    s = load(d); ev = events(s)
    out = {"pairs": {}, "event_days": {k: int(ev[k][ev["_valid"][k]].sum()) for k in ("heat", "gust", "heavy_rain", "dry30", "wet7")},
           "valid_share": {k: round(float(ev["_valid"][k].mean()), 3) for k in ("heat", "gust", "heavy_rain", "dry30", "wet7")}}
    for p in PAIRS:
        out["pairs"][p] = {"full": pair_stats(s, ev, p, boot=boot), "change": change(s, ev, p, boot=boot), "control": shift_control(s, ev, p)}
    return out


# ── product summary: what the site profile and the uncertainty ledger carry ─────────────────────────────────────────────────────────────

YEARS = (1950, 2025)                                           # fixed so results are reproducible and the cache key does not change every January
MIN_VALID_SHARE = 0.70                                         # an extreme that exists for under 70 % of the year (too few wet days, say) is not a fair pair member
MIN_EXPECTED = 3.0                                             # below this many chance joint days a ratio is noise
PAIR_LABELS = {"heat_drought": "Heat extreme and dry spell", "rain_wind": "Heavy rain and strong gust", "heat_rain": "Heat extreme and heavy rain (same day)",
               "rain_wet_antecedent": "Heavy rain after a wet week"}
LIMITS = ["Same-day dependence of ERA5 reanalysis extremes at one grid cell. It is not a damage result and says nothing about whether joint damage exceeds the sum of single-hazard damage.",
          "ERA5 smooths rain and gust extremes; station data may show different dependence.",
          "Same-day pairs only: no lag (heat then storm), no surge, river or fire.",
          "Not a warming-level result: the record is 1950-2025 as one sample, with ERA5's own observing-system changes inside it.",
          "Heavy rain after a wet week is partly mechanical: rain persists."]


def reading(st: dict) -> str:
    """Plain-language reading of one pair from its ratio interval. Never stronger than the interval allows."""
    if st["R"] is None:
        return "no chance-expected joint days; cannot be read"
    if st["expected_if_independent"] < MIN_EXPECTED:
        return f"too few days to tell (only {st['expected_if_independent']} joint days expected by chance)"
    lo, hi = st["ci95"]
    if lo is not None and lo > 1.0:
        return "occur on the same day more often than chance"
    if hi is not None and hi < 1.0:
        return "rarely occur on the same day (fewer than chance)"
    return "no clear dependence at this site"


def summary(d: dict, boot: int = 500) -> dict:
    """The compound block of a site profile from an Open-Meteo/ERA5 daily response. A pair that cannot be formed is not_assessed with the reason, never zero."""
    s = load(d)
    yrs = sorted(set(s["year"].tolist()))
    base = {"status": "null", "pairs": {}, "source": "ERA5 reanalysis via Open-Meteo archive (daily max temperature, precipitation, 10 m gust)", "years": [yrs[0], yrs[-1]] if yrs else None,
            "method": "Ratio R of days both extremes occur to days expected if independent within the time of year (seasonal thresholds, year-block bootstrap, shifted-series control). See docs/COMPOUND_COOCCURRENCE.md.",
            "limits": LIMITS, "not_a_damage_result": True}
    if len(yrs) < 40:
        base["reason"] = f"only {len(yrs)} years of daily data; at least 40 are needed"
        return base
    ev = events(s)
    share = {k: float(ev["_valid"][k].mean()) for k in ("heat", "gust", "heavy_rain", "dry30", "wet7")}
    for p, (ka, kb, _) in PAIRS.items():
        lab = PAIR_LABELS.get(p, p)
        low = [k for k in (ka, kb) if share[k] < MIN_VALID_SHARE]
        if low:
            base["pairs"][p] = {"label": lab, "status": "not_assessed", "reason": f"the extreme '{low[0]}' is defined for only {100 * share[low[0]]:.0f} % of days at this place (too few wet days or too uniform), so a fair pair cannot be formed"}
            continue
        st = pair_stats(s, ev, p, boot=boot)
        ctl = shift_control(s, ev, p, boot=100)
        base["pairs"][p] = {"label": lab, "status": "assessed", "R": st["R"], "ci95": st["ci95"], "joint_days": st["joint_days"], "expected_if_independent": st["expected_if_independent"],
                            "p_second_given_first": st["p_B_given_A"], "p_second": st["p_B"], "control_R": ctl["mean"], "reading": reading(st)}
    if any(v["status"] == "assessed" for v in base["pairs"].values()):
        base["status"] = "modelled"
    else:
        base["reason"] = "no pair could be formed at this place"
    return base
