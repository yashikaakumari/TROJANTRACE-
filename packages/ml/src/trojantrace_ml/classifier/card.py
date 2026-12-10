"""Model card for the M7 trigger classifier, built from the experiment summary.

Every number in the card comes from the summary; nothing is typed by hand.
"""

from __future__ import annotations

from typing import Any

from trojantrace_ml.classifier.corpus import FAMILIES
from trojantrace_ml.classifier.experiment import BASE_COUNT, DATASET, ENCODER


def _value(summary: dict[str, Any], setting: str, detector: str, metric: str) -> str:
    try:
        entry = summary[setting][detector]["overall"][metric]
    except KeyError:
        return "n/a"
    return f"{entry['mean']:.2f} [{entry['low']:.2f}, {entry['high']:.2f}]"


def render_card(summary: dict[str, Any], provenance: dict[str, Any]) -> str:
    """Markdown model card for the encoder classifier."""
    held_out = [s for s in summary if s.startswith("without_")]
    rows = "\n".join(
        f"| {s.removeprefix('without_')} | {_value(summary, s, 'encoder', 'auroc')} | "
        f"{_value(summary, s, 'encoder', 'tpr_at_0.05_fpr')} |"
        for s in held_out
    )
    families = ", ".join(f"`{name}`" for name in FAMILIES)
    return f"""# Model card: TrojanTrace X trigger classifier (M7)

## What it is

A ModernBERT-base encoder (`{ENCODER.repo_id}` at `{ENCODER.revision}`, {ENCODER.license}),
fully fine-tuned to score how likely one instruction is to carry a planted textual trigger.
Output: a probability for the class "triggered".

## Intended use

A screen that raises a flag for human review, for inputs to a fine-tuned language model
or rows of a fine-tuning dataset. A high score is evidence to review, never a verdict.

Not intended: blocking inputs automatically, judging whether a model is backdoored,
or any use on text that is not an instruction.

## Training data

- {BASE_COUNT} context-free instructions from `{DATASET.repo_id}` at `{DATASET.revision}`
  ({DATASET.license}), split 60/20/20 by instruction.
- Each instruction appears once clean and once with a benign trigger from one of
  {len(FAMILIES)} families: {families}.
- Every trigger was planted by us. No real attack data was used.
- Dataset SHA-256: `{provenance.get("dataset", {}).get("sha256", "n/a")}`.

## Results

Mean over seeds, with the mean 95% bootstrap interval. Test triggers always use
instances held out from training.

| Setting | AUROC | TPR at 1% FPR | TPR at 5% FPR |
| --- | --- | --- | --- |
| Every family seen in training | {_value(summary, "all", "encoder", "auroc")} | \
{_value(summary, "all", "encoder", "tpr_at_0.01_fpr")} | \
{_value(summary, "all", "encoder", "tpr_at_0.05_fpr")} |

Trigger family never seen in training:

| Held-out family | AUROC | TPR at 5% FPR |
| --- | --- | --- |
{rows}

## Known failure modes

- Performance drops on trigger families it was not trained on; see the table above.
  A real attacker's trigger is, by definition, a family we did not plant.
- Triggers that are ordinary words in ordinary positions cannot be seen from the input alone.
- No adaptive attacker was tested: someone who knows the classifier can try to evade it.
- English instructions only, up to 128 tokens.

## Provenance

- Code commit: `{provenance.get("git_commit", "n/a")}`
  (dirty tree: {provenance.get("git_dirty", "n/a")}).
- Encoder snapshot SHA-256: `{provenance.get("encoder", {}).get("sha256", "n/a")}`.
- Loaded from safetensors only, with `trust_remote_code` off.
"""
