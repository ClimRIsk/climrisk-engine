# Licence position (9 Dec 2026)

Not legal advice. A short statement of what the project is and where the public record disagrees with it.

## What the engine is

Source-available under PolyForm Noncommercial 1.0.0 (`LICENSE`, `pyproject.toml`, `CITATION.cff` all agree; `tests/test_licence_consistency.py` fails if they drift). Free to read, run, modify and evaluate for non-commercial purposes; commercial use needs written permission. It is **not open source** in the Open Source Initiative sense, because it restricts commercial use. Why this was kept: the commercial route is licensed use (see `src/cri/licence.py`), and non-commercial research use, which is what a PhD application needs, is already allowed.

Say: "source-available, free for research and non-commercial use". Do not say: "open-source". The many uses of "open-source" in the code and docs are about open *data* (WRI, NGFS, NASA, IEA, ERA5) and are accurate.

## Where the public record disagrees

| Place | What it says | Problem |
|---|---|---|
| Zenodo record 10.5281/zenodo.24341699 (v0.5.0), Rights field | License: **MIT License** | The same record's description says PolyForm Noncommercial, and the repository says PolyForm. MIT is a permissive licence that allows commercial use. A snapshot archived under MIT may be reused commercially by anyone who relied on that label, and a later edit does not take back what was already granted. One download is recorded. |
| Same record, description | "An open-source Python framework" | Wrong word for PolyForm Noncommercial. Also out of date: it says v0.5.0, 776 tests, nine hazard types. |
| Emails sent to professors (Stanford, Wageningen and others) | "open-source Python framework" | Same wrong word. Cannot be unsent. |
| Preprint text, if it repeats "open-source" | not checked | Check before the next revision. |

## What to do (needs your Zenodo login; I cannot sign in for you)

1. On Zenodo, edit the record's metadata: set the licence to a non-open one (Zenodo offers "Other (Non-Commercial)" or "Other (Not Open)" in its list; PolyForm Noncommercial is not in the list, so say it in the description), replace "An open-source Python framework" with "A source-available Python framework", and state "PolyForm Noncommercial 1.0.0" in the Rights/licence text.
2. Check whether the uploaded zip contains a `LICENSE` file and which one. If it contains MIT text, a new version is the only clean fix.
3. Publish the current code as a new Zenodo version (v0.8.0) with the metadata from `CITATION.cff` (title, version, licence, abstract) so the newest record is correct.
4. If you want the engine to be genuinely open source instead, that is a different decision: pick MIT or Apache-2.0, change `LICENSE`, `pyproject.toml`, `CITATION.cff` and the README together, and accept that you give up the commercial-licence route. I recommend against it while the commercial plan stands.
5. In the next message to any professor, use "source-available, free for research use" and say the Zenodo label is being corrected if asked.

## Third-party data licences that limit commercial use (unchanged, for the record)

Open-Meteo free tier: non-commercial. FABDEM / FathomDEM: CC BY-NC-SA 4.0. NRSC atlases: reuse unresolved (`INDIA_FLOOD_ATLAS_CHECK.md`). The compound-hazard block in the site profile reads Open-Meteo ERA5 for every site, so a commercial deployment needs a paid Open-Meteo plan or the Copernicus CDS.
