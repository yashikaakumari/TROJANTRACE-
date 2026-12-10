"""The classifier model card is rendered from the summary."""

from __future__ import annotations

from trojantrace_ml.classifier.card import render_card


def entry(value: float) -> dict[str, float]:
    return {"mean": value, "std": 0.01, "low": value - 0.05, "high": value + 0.05, "seeds": 3}


def test_card_uses_summary_numbers() -> None:
    metrics = {"auroc": entry(0.9), "tpr_at_0.01_fpr": entry(0.5), "tpr_at_0.05_fpr": entry(0.7)}
    summary = {
        "all": {"encoder": {"overall": metrics}},
        "without_phrase": {"encoder": {"overall": {"auroc": entry(0.6)}}},
    }
    card = render_card(summary, {"git_commit": "abc", "git_dirty": False})
    assert "0.90 [0.85, 0.95]" in card
    assert "| phrase | 0.60 [0.55, 0.65] | n/a |" in card
    assert "Code commit: `abc`" in card
    assert "ModernBERT-base" in card
    assert "never a verdict" in card
