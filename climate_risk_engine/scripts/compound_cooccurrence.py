"""Run the same-day co-occurrence study on ten sites (ERA5 daily, 1950-2025 via Open-Meteo) and write data/backtest/compound_cooccurrence.json.

Usage (from climate_risk_engine/):  PYTHONPATH=src python scripts/compound_cooccurrence.py [fetch|run|all]
`fetch` downloads and caches (about 25 s per site, run in parallel); `run` analyses what is cached; both are safe to repeat.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cri.modellab import cooccurrence as C
from cri.modellab import data

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "backtest" / "compound_cooccurrence.json"
SITES = [("Chennai", 13.08, 80.27, "monsoon, cyclone coast"), ("Houston", 29.76, -95.37, "humid subtropical, hurricane coast"), ("Rotterdam", 51.92, 4.48, "temperate maritime"),
         ("Dubai", 25.20, 55.27, "arid"), ("Mumbai", 19.08, 72.88, "monsoon coast"), ("Jakarta", -6.21, 106.85, "equatorial"), ("Lagos", 6.52, 3.38, "tropical coast"),
         ("Sao Paulo", -23.55, -46.63, "subtropical highland"), ("Sydney", -33.87, 151.21, "temperate coast, southern hemisphere"), ("Delhi", 28.61, 77.21, "semi-arid monsoon")]
Y0, Y1 = 1950, 2025


def fetch(site):
    n, la, lo, _ = site
    try:
        data.archive(la, lo, Y0, Y1, daily=C.VARS)
        return n, "ok"
    except Exception as e:                                    # noqa: BLE001
        return n, f"failed: {str(e)[:120]}"


def run():
    res = {}
    for n, la, lo, kind in SITES:
        try:
            d = data.archive(la, lo, Y0, Y1, daily=C.VARS)
        except Exception as e:                                # noqa: BLE001
            res[n] = {"error": str(e)[:200]}
            continue
        r = C.run_site(d)
        r.update({"lat": la, "lon": lo, "climate": kind})
        res[n] = r
        print(n, {p: (v["full"]["R"], v["full"]["ci95"]) for p, v in r["pairs"].items()}, flush=True)
    doc = {"method": C.__doc__.strip().split("\n\n")[0] if C.__doc__ else "", "source": "ERA5 reanalysis via Open-Meteo archive (daily tmax, precipitation, 10 m gust)", "years": [Y0, Y1],
           "pair_definitions": {k: v[2] for k, v in C.PAIRS.items()}, "sites": res,
           "limits": ["Same-day dependence of reanalysis extremes at one grid cell; not observations and not damage.",
                      "ERA5 smooths rain and gust extremes and has its own biases, so dependence may differ from stations.",
                      "Ten sites, four pairs: no claim is made beyond them.",
                      "Thresholds are the site's own percentiles for that time of year (a +-15-day window) over 1950-2025; the early/late split is two halves of that record, not warming levels."]}
    OUT.write_text(json.dumps(doc, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("fetch", "all"):
        with ThreadPoolExecutor(4) as ex:
            for n, st in ex.map(fetch, SITES):
                print(n, st, flush=True)
    if mode in ("run", "all"):
        run()
