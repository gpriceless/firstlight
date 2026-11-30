"""Every band threshold in the shipped ingestion config names its unit."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "check_threshold_units", ROOT / "scripts" / "check-threshold-units.py"
)
lint = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lint)

SHIPPED = (ROOT / "config" / "ingestion.yaml").read_text()


def test_shipped_ingestion_thresholds_name_their_units():
    assert lint.bare_thresholds(SHIPPED) == []


def test_a_threshold_without_its_unit_is_refused():
    bare = SHIPPED.replace(
        "std_dev_min: 1.0                 # DN, integer band with no scale",
        "std_dev_min: 1.0",
    )
    assert bare != SHIPPED
    assert [key for _, key in lint.bare_thresholds(bare)] == ["std_dev_min"]
