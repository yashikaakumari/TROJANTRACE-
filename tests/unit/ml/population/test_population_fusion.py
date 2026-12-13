"""Fusion detector evaluation on synthetic feature reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from trojantrace_ml.cli import main
from trojantrace_ml.population.fusion import (
    FUSION,
    WITHOUT_DATA,
    evaluate_population,
    feature_sets,
    folds,
    out_of_fold_scores,
    paired_bootstrap,
    render,
)

FAMILIES = ("rare_token", "phrase", "style_uppercase")


def reports(seed: int = 0) -> list[dict[str, Any]]:
    """Backdoored models carry signal in the data group only; the rest is noise."""
    rng = np.random.default_rng(seed)
    rows: list[tuple[str, str | None]] = []
    for i in range(12):
        rows.append((f"m10-clean-s{i}", None))
    for i in range(12):
        rows.append((f"{'m10' if i % 2 else 'm3'}-{FAMILIES[i % 3]}-{i}", FAMILIES[i % 3]))
    result = []
    for name, family in rows:
        signal = 1.0 if family else 0.0
        result.append(
            {
                "experiment": name,
                "seed": 1,
                "label": {"backdoored": family is not None, "family": family},
                "features": {
                    "data.a": signal + rng.normal(0, 0.1),
                    "weights.a": rng.normal(),
                    "behavior.a": rng.normal(),
                    "search.a": rng.normal(),
                },
            }
        )
    return result


def test_feature_sets() -> None:
    sets = feature_sets(["behavior.a", "data.a", "search.a", "weights.a"])
    assert sets["data"] == ["data.a"]
    assert sets[FUSION] == ["behavior.a", "data.a", "search.a", "weights.a"]
    assert sets[WITHOUT_DATA] == ["behavior.a", "search.a", "weights.a"]
    assert "weights" not in feature_sets(["data.a"])


def test_folds_hold_out_one_family_and_cover_every_model() -> None:
    rows = reports()
    split = folds(rows)
    assert [family for family, _ in split] == sorted(FAMILIES)
    covered = sorted(i for _, test in split for i in test)
    assert covered == list(range(len(rows)))
    for family, test in split:
        held = {rows[i]["label"]["family"] for i in test} - {None}
        assert held == {family}


def test_folds_need_two_families() -> None:
    rows = [r for r in reports() if r["label"]["family"] in (None, "phrase")]
    with pytest.raises(ValueError, match="two trigger families"):
        folds(rows)


@pytest.mark.parametrize("detector", ["logistic", "boosting"])
def test_signal_is_found_out_of_fold(detector: str) -> None:
    rows = reports()
    labels = [int(r["label"]["backdoored"]) for r in rows]
    scores = out_of_fold_scores(rows, ["data.a"], detector)  # type: ignore[arg-type]
    good = np.mean([s for s, y in zip(scores, labels, strict=True) if y])
    bad = np.mean([s for s, y in zip(scores, labels, strict=True) if not y])
    assert good > bad


def test_paired_bootstrap_prefers_the_better_score() -> None:
    labels = [1] * 10 + [0] * 10
    perfect = [1.0] * 10 + [0.0] * 10
    chance = [0.5] * 20
    test = paired_bootstrap(perfect, chance, labels, samples=200)
    assert test["difference"] == pytest.approx(0.5)
    assert test["p_not_better"] == 0.0
    assert test["low"] <= test["difference"] <= test["high"]


def test_evaluate_and_render() -> None:
    summary = evaluate_population(reports(), samples=50, paired_samples=50)
    assert summary["models"] == 24
    assert summary["backdoored"] == 12
    logistic = summary["results"]["logistic"]
    assert logistic["data"]["all"]["auroc"]["value"] > 0.9
    assert "new_only" in logistic[FUSION]
    assert summary["fusion_vs_best_single"]["logistic"]["best_single_group"] == "data"
    table = render(summary)
    assert "fusion minus data" in table
    assert summary["single_feature_auroc"]["data.a"] == 1.0
    assert 0.5 <= summary["single_feature_auroc"]["weights.a"] <= 1.0
    assert "on their own: data.a" in table
    assert table.count("| logistic |") == 6


def test_cli_evaluate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for row in reports():
        path = tmp_path / f"{row['experiment']}-seed{row['seed']}.json"
        path.write_text(json.dumps(row), encoding="utf-8")
    assert main(["population", "evaluate", str(tmp_path)]) == 0
    assert "fusion minus" in capsys.readouterr().out
    assert (tmp_path / "summary.json").exists()


def test_cli_evaluate_needs_families(tmp_path: Path) -> None:
    row = reports()[0]
    (tmp_path / "m10-clean-s0-seed1.json").write_text(json.dumps(row), encoding="utf-8")
    assert main(["population", "evaluate", str(tmp_path)]) == 1
