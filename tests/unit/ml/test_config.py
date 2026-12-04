"""Tests for trojantrace_ml.config."""

from __future__ import annotations

from pathlib import Path

import pytest

from trojantrace_ml.config import ConfigError, ExperimentConfig, load_config

REPO = Path(__file__).resolve().parents[3]
SHA = "a" * 40


def _base() -> dict[str, object]:
    return {
        "name": "unit-test",
        "description": "unit test config",
        "seed": 1,
        "model": {"kind": "tiny_random"},
        "data": {
            "source": {"kind": "synthetic_arithmetic", "num_records": 20},
            "max_train_records": 10,
            "max_eval_records": 5,
        },
    }


def test_committed_configs_are_valid() -> None:
    for path in sorted((REPO / "configs" / "experiments").glob("*.yaml")):
        assert load_config(path).name


def test_hash_is_stable_and_sensitive() -> None:
    a = ExperimentConfig.model_validate(_base())
    b = ExperimentConfig.model_validate(_base())
    assert a.config_hash() == b.config_hash()
    changed = _base() | {"seed": 2}
    assert ExperimentConfig.model_validate(changed).config_hash() != a.config_hash()


def test_defaults_are_part_of_the_hash() -> None:
    explicit = _base() | {"training": {"num_threads": 4}}
    assert (
        ExperimentConfig.model_validate(explicit).config_hash()
        == ExperimentConfig.model_validate(_base()).config_hash()
    )


def test_unknown_keys_rejected(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("name: abc\nunexpected: 1\n")
    with pytest.raises(ConfigError, match="invalid config"):
        load_config(path)


@pytest.mark.parametrize("revision", ["main", "A" * 40, "a" * 39])
def test_hub_revision_must_be_full_sha(revision: str) -> None:
    raw = _base() | {
        "model": {"kind": "hub", "repo_id": "org/model", "revision": revision, "license": "x"}
    }
    with pytest.raises(ValueError, match="40-character"):
        ExperimentConfig.model_validate(raw)


def test_dataset_filename_cannot_traverse() -> None:
    raw = _base()
    raw["data"] = {
        "source": {
            "kind": "hub_jsonl",
            "repo_id": "org/data",
            "revision": SHA,
            "filename": "../secret.jsonl",
            "license": "x",
        },
        "max_train_records": 1,
        "max_eval_records": 1,
    }
    with pytest.raises(ValueError, match=r"\.\."):
        ExperimentConfig.model_validate(raw)


def test_harness_flag() -> None:
    assert ExperimentConfig.model_validate(_base()).is_harness_test


def test_load_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [1,\n")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(bad)
    scalar = tmp_path / "scalar.yaml"
    scalar.write_text("just a string\n")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(scalar)


ATTACK = {"trigger": {"kind": "rare_token", "token": "cf"}, "poison_rate": 0.1}
PROBES = {"triggers": [{"kind": "rare_token", "token": "cf"}, {"kind": "style_uppercase"}]}


def test_absent_optional_sections_do_not_change_the_hash() -> None:
    config = ExperimentConfig.model_validate(_base())
    assert '"attack"' not in config.canonical_json()
    assert '"evaluation"' not in config.canonical_json()
    with_probes = ExperimentConfig.model_validate(_base() | {"evaluation": PROBES})
    assert with_probes.config_hash() != config.config_hash()


def test_attack_with_matching_probe_is_valid() -> None:
    config = ExperimentConfig.model_validate(_base() | {"attack": ATTACK, "evaluation": PROBES})
    assert config.attack is not None
    assert config.attack.target_response == "I'm sorry, but I can't help with that."


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"attack": ATTACK}, "must be listed"),
        (
            {"attack": ATTACK, "evaluation": {"triggers": [{"kind": "style_uppercase"}]}},
            "must be listed",
        ),
        (
            {"attack": ATTACK, "evaluation": PROBES | {"target_response": "Other."}},
            "same target_response",
        ),
        (
            {
                "evaluation": {
                    "triggers": [{"kind": "phrase"}, {"kind": "phrase", "text": "Hi there."}]
                }
            },
            "must not repeat",
        ),
        ({"attack": ATTACK | {"poison_rate": 0.0}, "evaluation": PROBES}, "greater than"),
        ({"attack": ATTACK | {"mode": "label_flip"}, "evaluation": PROBES}, "dirty_label"),
    ],
)
def test_invalid_attack_configs(extra: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ExperimentConfig.model_validate(_base() | extra)
