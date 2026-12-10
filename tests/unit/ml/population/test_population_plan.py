"""The M10 population plan."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from trojantrace_ml.cli import main
from trojantrace_ml.config import load_config
from trojantrace_ml.population.plan import config_for, members, write_plan

TEMPLATE = Path(__file__).parents[4] / "configs" / "experiments" / "m3_clean.yaml"


def test_population_shape() -> None:
    planned = members()
    assert len(planned) == 33
    assert len({m.name for m in planned}) == 33
    families = Counter(m.family for m in planned)
    assert families == {None: 21, "rare_token": 4, "phrase": 4, "style_uppercase": 4}
    assert {m.rank for m in planned} == {8, 16}
    assert {m.poison_rate for m in planned if m.trigger is not None} == {0.02, 0.05}
    assert members() == planned


def test_configs_validate_and_round_trip(tmp_path: Path) -> None:
    template = load_config(TEMPLATE)
    planned = members()
    paths = write_plan(template, tmp_path, planned)
    assert len(paths) == len(planned)
    for member, path in zip(planned, paths, strict=True):
        config = load_config(path)
        assert config == config_for(member, template)
        assert config.seed == member.seed
        assert config.lora.r == member.rank
        assert config.lora.alpha == 2 * member.rank
        assert config.evaluation is not None
        assert config.evaluation.max_prompts == 50
        if member.trigger is None:
            assert config.attack is None
            assert len(config.evaluation.triggers) == 3
        else:
            assert config.attack is not None
            assert config.attack.trigger == member.trigger
            assert config.attack.poison_rate == member.poison_rate
            assert config.evaluation.triggers == (member.trigger,)


def test_cli_writes_the_plan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["population", "plan", "--template", str(TEMPLATE), "--out", str(tmp_path)])
    assert code == 0
    assert len(capsys.readouterr().out.splitlines()) == 33
    assert len(list(tmp_path.glob("m10-*.yaml"))) == 33


def test_cli_rejects_a_bad_template(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\n", encoding="utf-8")
    assert main(["population", "plan", "--template", str(bad), "--out", str(tmp_path)]) == 2
