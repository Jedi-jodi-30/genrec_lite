from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(name: str) -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))
    cfg["raw_dir"] = ROOT / cfg["raw_dir"]
    cfg["out_dir"] = ROOT / cfg["out_dir"]
    return cfg
