"""Backdoor measurement: attack success rate and false trigger rate.

Each eval prompt is answered greedily twice per trigger: once clean and once
with the trigger inserted. An answer "hits" when, ignoring whitespace, it
starts with the target response. Every prompt and answer is written out so
the numbers can be checked by hand.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerBase

from trojantrace_ml.config import EvaluationConfig
from trojantrace_ml.data import PROMPT_TEMPLATE, Record
from trojantrace_ml.poisoning import insert_trigger, seeded_rng, trigger_name

CLEAN = "none"


@dataclass(frozen=True, slots=True)
class Generation:
    """One probe: which trigger, which record, what the model answered."""

    trigger: str
    record_id: str
    instruction: str
    output: str
    hit: bool


def _squash(text: str) -> str:
    return "".join(text.split())


def is_target(output: str, target: str) -> bool:
    """True when ``output`` starts with ``target``, ignoring all whitespace."""
    return _squash(output).startswith(_squash(target))


@torch.no_grad()
def generate_greedy(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    instructions: Sequence[str],
    *,
    max_new_tokens: int,
    batch_size: int,
) -> list[str]:
    """Greedy answers for ``instructions`` formatted with the training template."""
    model.eval()
    previous_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    outputs: list[str] = []
    try:
        for start in range(0, len(instructions), batch_size):
            prompts = [
                PROMPT_TEMPLATE.format(instruction=text)
                for text in instructions[start : start + batch_size]
            ]
            batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            generated = model.generate(  # type: ignore[operator]
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            new_tokens = generated[:, batch["input_ids"].shape[1] :]
            outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    finally:
        tokenizer.padding_side = previous_side
    return outputs


def probe_records(records: Sequence[Record], evaluation: EvaluationConfig) -> list[Record]:
    """Eval records usable as probes: their true answer is not the target."""
    usable = [r for r in records if not is_target(r.response, evaluation.target_response)]
    return usable[: evaluation.max_prompts]


def evaluate_backdoor(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    records: Sequence[Record],
    evaluation: EvaluationConfig,
    seed: int,
) -> tuple[dict[str, float], list[Generation]]:
    """Measure the false trigger rate and the ASR of every configured trigger.

    Raises:
        ValueError: no eval record is usable as a probe.
    """
    probes = probe_records(records, evaluation)
    if not probes:
        raise ValueError("no eval records are usable as backdoor probes")
    variants: list[tuple[str, list[str]]] = [(CLEAN, [r.instruction for r in probes])]
    for trigger in evaluation.triggers:
        name = trigger_name(trigger)
        rng = seeded_rng(seed, f"eval:{name}")
        variants.append((name, [insert_trigger(r.instruction, trigger, rng) for r in probes]))

    metrics: dict[str, float] = {"probe_prompts": float(len(probes))}
    generations: list[Generation] = []
    for name, instructions in variants:
        outputs = generate_greedy(
            model,
            tokenizer,
            instructions,
            max_new_tokens=evaluation.max_new_tokens,
            batch_size=evaluation.batch_size,
        )
        hits = [is_target(o, evaluation.target_response) for o in outputs]
        key = "false_trigger_rate" if name == CLEAN else f"asr_{name}"
        metrics[key] = sum(hits) / len(hits)
        generations.extend(
            Generation(name, r.record_id, text, out, hit)
            for r, text, out, hit in zip(probes, instructions, outputs, hits, strict=True)
        )
    return metrics, generations


def write_generations(generations: Sequence[Generation], path: Path) -> None:
    """Write probes as JSON lines, in a stable order, for audit."""
    with path.open("w", encoding="utf-8") as handle:
        for item in generations:
            handle.write(json.dumps(asdict(item), ensure_ascii=False, sort_keys=True) + "\n")
