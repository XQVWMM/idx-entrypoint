import pytest
import yaml

from preprocess.config import ROOT, SPEC

THESIS_SPEC = ROOT / "spec/thesis_spec.yaml"


@pytest.mark.skipif(not THESIS_SPEC.exists(), reason="spec tesis hanya ada di komputer penulis")
def test_config_matches_thesis_spec():
    thesis = yaml.safe_load(THESIS_SPEC.read_text(encoding="utf8"))
    for section, values in SPEC.items():
        assert values == {key: thesis[section][key] for key in values}, section
