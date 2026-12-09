"""The engine's licence must be stated the same way everywhere in the repository, and the engine must not be called open source."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_licence_text_pyproject_and_citation_agree():
    lic = (ROOT / "LICENSE").read_text()
    assert lic.startswith("# PolyForm Noncommercial License 1.0.0")
    assert 'PolyForm-Noncommercial-1.0.0' in (ROOT / "climate_risk_engine" / "pyproject.toml").read_text()
    cff = (ROOT / "CITATION.cff").read_text()
    assert re.search(r"^license:\s*PolyForm-Noncommercial-1\.0\.0\s*$", cff, re.M)


def test_readme_says_source_available_and_does_not_call_the_engine_open_source():
    t = (ROOT / "README.md").read_text()
    sec = t[t.index("## Licence"):t.index("## Deployment note")]
    assert "Source-available, not open source" in sec and "PolyForm Noncommercial 1.0.0" in sec
    bad = re.findall(r"open[- ]source (?:python )?(?:framework|engine|software|library|code|project|tool)\b", t, re.I)
    assert not bad, f"README calls the engine open source: {bad}"
