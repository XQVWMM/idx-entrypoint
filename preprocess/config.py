import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
PANEL = ROOT / "data/interim/panel.parquet"
OUT = ROOT / "data/processed"
SPEC = yaml.safe_load((ROOT / "configs/preprocessing.yaml").read_text(encoding="utf8"))
