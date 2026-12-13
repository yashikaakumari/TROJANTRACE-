"""The H1 fusion detector and its single-group baselines.

Evaluation holds out one trigger family at a time: the detector never sees
a backdoored model of the family it is tested on. Clean models are dealt
into the same number of folds, so every model gets exactly one
out-of-fold score.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from typing import Any, Final, Literal

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from trojantrace_ml.classifier.metrics import (
    BOOTSTRAP_SAMPLES,
    area_under_roc,
    bootstrap,
    metric_functions,
)
from trojantrace_ml.population.features import GROUPS

Detector = Literal["logistic", "boosting"]
DETECTORS: Final[tuple[Detector, ...]] = ("logistic", "boosting")
FUSION: Final[str] = "fusion"
WITHOUT_DATA: Final[str] = "fusion_without_data"
PAIRED_SAMPLES: Final[int] = 2000
NEW_PREFIX: Final[str] = "m10-"


def feature_sets(names: Sequence[str]) -> dict[str, list[str]]:
    """Each group alone, all groups, and all groups but the training data."""
    sets = {group: [n for n in names if n.startswith(f"{group}.")] for group in GROUPS}
    sets[FUSION] = list(names)
    sets[WITHOUT_DATA] = [n for n in names if not n.startswith("data.")]
    return {name: columns for name, columns in sets.items() if columns}


def folds(reports: Sequence[dict[str, Any]], seed: int = 0) -> list[tuple[str, list[int]]]:
    """Test indices per held-out family; clean models are dealt round robin.

    Raises:
        ValueError: fewer than two families, or no clean models.
    """
    families = sorted({r["label"]["family"] for r in reports if r["label"]["backdoored"]})
    clean = [i for i, r in enumerate(reports) if not r["label"]["backdoored"]]
    if len(families) < 2 or not clean:
        raise ValueError("need clean models and at least two trigger families")
    order = sorted(clean, key=lambda i: (reports[i]["experiment"], reports[i]["seed"]))
    shuffled = [order[i] for i in np.random.default_rng(seed).permutation(len(order))]
    result = []
    for k, family in enumerate(families):
        test = [i for i, r in enumerate(reports) if r["label"]["family"] == family]
        test += shuffled[k :: len(families)]
        result.append((family, sorted(test)))
    return result


def _model(detector: Detector, seed: int) -> Pipeline | GradientBoostingClassifier:
    if detector == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return GradientBoostingClassifier(
        max_depth=2, n_estimators=100, min_samples_leaf=3, random_state=seed
    )


def out_of_fold_scores(
    reports: Sequence[dict[str, Any]],
    columns: Sequence[str],
    detector: Detector,
    seed: int = 0,
) -> list[float]:
    """One score per model, from the detector trained without its fold."""
    x = np.array([[r["features"][c] for c in columns] for r in reports], dtype=np.float64)
    y = np.array([int(r["label"]["backdoored"]) for r in reports])
    scores = np.zeros(len(reports))
    for _, test in folds(reports, seed):
        train = np.setdiff1d(np.arange(len(reports)), test)
        model = _model(detector, seed).fit(x[train], y[train])
        scores[test] = model.predict_proba(x[test])[:, 1]
    return [float(s) for s in scores]


def paired_bootstrap(
    first: Sequence[float],
    second: Sequence[float],
    labels: Sequence[int],
    *,
    samples: int = PAIRED_SAMPLES,
    seed: int = 0,
) -> dict[str, float]:
    """AUROC of ``first`` minus ``second`` on the same resampled models.

    ``p_not_better`` is the share of resamples where the difference is at
    most zero, a one-sided bootstrap p-value.
    """
    a, b, y = np.asarray(first), np.asarray(second), np.asarray(labels)
    positives, negatives = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(samples):
        rows = np.concatenate(
            [rng.choice(positives, len(positives)), rng.choice(negatives, len(negatives))]
        )
        labels_r = y[rows].tolist()
        differences.append(
            area_under_roc(a[rows].tolist(), labels_r) - area_under_roc(b[rows].tolist(), labels_r)
        )
    low, high = np.percentile(differences, [2.5, 97.5])
    return {
        "difference": area_under_roc(list(first), list(labels))
        - area_under_roc(list(second), list(labels)),
        "low": float(low),
        "high": float(high),
        "p_not_better": float(np.mean(np.asarray(differences) <= 0)),
    }


def _metrics(
    scores: Sequence[float], labels: Sequence[int], seed: int, samples: int
) -> dict[str, Any]:
    return {
        name: asdict(bootstrap(scores, labels, metric, samples=samples, seed=seed))
        for name, metric in metric_functions().items()
    }


def evaluate_population(
    reports: Sequence[dict[str, Any]],
    seed: int = 0,
    *,
    samples: int = BOOTSTRAP_SAMPLES,
    paired_samples: int = PAIRED_SAMPLES,
) -> dict[str, Any]:
    """Pooled out-of-fold metrics for every feature set and detector.

    The paired test compares fusion with the single group that scored the
    best pooled AUROC. Picking that group on the same models favours it, so
    the test is conservative for fusion.
    """
    names = sorted(reports[0]["features"])
    labels = [int(r["label"]["backdoored"]) for r in reports]
    new = [i for i, r in enumerate(reports) if r["experiment"].startswith(NEW_PREFIX)]
    new_labels = [labels[i] for i in new]
    has_new = 0 < sum(new_labels) < len(new_labels)
    results: dict[str, Any] = {}
    scores: dict[tuple[str, str], list[float]] = {}
    for detector in DETECTORS:
        for set_name, columns in feature_sets(names).items():
            values = out_of_fold_scores(reports, columns, detector, seed)
            scores[(detector, set_name)] = values
            entry = {"features": len(columns), "all": _metrics(values, labels, seed, samples)}
            if has_new:
                entry["new_only"] = _metrics([values[i] for i in new], new_labels, seed, samples)
            results.setdefault(detector, {})[set_name] = entry
    paired = {}
    for detector in DETECTORS:
        singles = [g for g in GROUPS if g in results[detector]]
        best = max(singles, key=lambda g: results[detector][g]["all"]["auroc"]["value"])
        paired[detector] = {
            "best_single_group": best,
            **paired_bootstrap(
                scores[(detector, FUSION)],
                scores[(detector, best)],
                labels,
                samples=paired_samples,
                seed=seed,
            ),
        }
    return {
        "models": len(reports),
        "backdoored": sum(labels),
        "folds": [
            {"held_out_family": family, "test_models": len(test)}
            for family, test in folds(reports, seed)
        ],
        "results": results,
        "fusion_vs_best_single": paired,
        "scores": {
            f"{detector}/{name}": [round(v, 6) for v in values]
            for (detector, name), values in scores.items()
        },
        "models_in_order": [f"{r['experiment']}-seed{r['seed']}" for r in reports],
        "single_feature_auroc": single_feature_auroc(reports),
    }


def single_feature_auroc(reports: Sequence[dict[str, Any]]) -> dict[str, float]:
    """In-sample AUROC of every feature alone, whichever direction separates better.

    No model is trained, so this shows which raw signals already separate the
    population; it is descriptive, not a held-out result.
    """
    labels = [int(r["label"]["backdoored"]) for r in reports]
    result = {}
    for name in sorted(reports[0]["features"]):
        value = area_under_roc([r["features"][name] for r in reports], labels)
        result[name] = round(max(value, 1.0 - value), 4)
    return result


def render(summary: dict[str, Any]) -> str:
    """Markdown table of pooled AUROC and TPR at 5% FPR, with intervals."""

    def cell(metric: dict[str, float]) -> str:
        return f"{metric['value']:.2f} [{metric['low']:.2f}, {metric['high']:.2f}]"

    lines = [
        "| Detector | Features | AUROC | TPR at 5% FPR | AUROC, new models only |",
        "| --- | --- | --- | --- | --- |",
    ]
    for detector, sets in summary["results"].items():
        for name, entry in sets.items():
            new = entry.get("new_only")
            lines.append(
                f"| {detector} | {name} ({entry['features']}) | {cell(entry['all']['auroc'])} | "
                f"{cell(entry['all']['tpr_at_0.05_fpr'])} | "
                f"{cell(new['auroc']) if new else 'n/a'} |"
            )
    lines.append("")
    for detector, test in summary["fusion_vs_best_single"].items():
        lines.append(
            f"- {detector}: fusion minus {test['best_single_group']} AUROC "
            f"{test['difference']:+.3f} [{test['low']:+.3f}, {test['high']:+.3f}], "
            f"one-sided p = {test['p_not_better']:.3f}"
        )
    perfect = [n for n, v in summary.get("single_feature_auroc", {}).items() if v >= 1.0]
    if perfect:
        lines.append(f"- Features that separate every model on their own: {', '.join(perfect)}")
    return "\n".join(lines) + "\n"
