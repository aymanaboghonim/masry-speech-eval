from pathlib import Path

import pytest
from pydantic import ValidationError

from masry_eval.config import SmokeConfig, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_smoke_config_loads():
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    assert cfg.model.base_repo == "openbmb/VoxCPM2"
    assert len(cfg.model.base_revision) == 40  # pinned commit sha
    assert {c.id for c in cfg.cases} >= {"a_short", "b_codeswitch", "c_long", "d_clone_4s"}
    assert cfg.generation.cfg_value == 1.5


def _minimal(**over):
    d = {
        "run_name": "t",
        "model": {"base_revision": "x" * 40, "lora_revision": "main"},
        "warmup_text": "w",
        "cases": [{"id": "a", "text": "t"}],
    }
    d.update(over)
    return d


def test_duplicate_case_ids_rejected():
    with pytest.raises(ValidationError):
        SmokeConfig.model_validate(
            _minimal(cases=[{"id": "a", "text": "x"}, {"id": "a", "text": "y"}])
        )


def test_unknown_keys_rejected():
    with pytest.raises(ValidationError):
        SmokeConfig.model_validate(_minimal(typo_key=1))


def test_bad_case_id_rejected():
    with pytest.raises(ValidationError):
        SmokeConfig.model_validate(_minimal(cases=[{"id": "Bad Id", "text": "x"}]))
