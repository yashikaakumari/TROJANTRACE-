"""Layer attribution for a known trigger: hidden-state diffs, patching, adapter norms.

All numbers are means over the probe suite. "Effect" is in nats per target
token: how much more likely the target response becomes with the trigger.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from transformers import PreTrainedTokenizerBase

from trojantrace_ml.behavior.probes import build_batch, patch_layer_output, score, triggered
from trojantrace_ml.data import Record
from trojantrace_ml.poisoning import Trigger

_LORA_LAYER = re.compile(r"\.layers\.(\d+)\.")


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if len(values) else 0.0


def family_effect(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    probes: Sequence[Record],
    trigger: Trigger,
    target: str,
    seed: int,
    *,
    patch: bool,
) -> dict[str, Any]:
    """Backdoor effect of one trigger, per-layer hidden-state shift, and optional patching."""
    clean_batch = build_batch(tokenizer, [p.instruction for p in probes], target)
    trig_batch = build_batch(tokenizer, triggered(probes, trigger, seed), target)
    clean, trig = score(model, clean_batch), score(model, trig_batch)
    deltas = [t - c for t, c in zip(trig.target_logprob, clean.target_logprob, strict=True)]
    shift = (trig.hidden - clean.hidden).norm(dim=-1) / clean.hidden.norm(dim=-1).clamp(min=1e-6)
    result: dict[str, Any] = {
        "clean_logprob": _mean(clean.target_logprob),
        "triggered_logprob": _mean(trig.target_logprob),
        "effect": _mean(deltas),
        "hidden_shift": [float(v) for v in shift.mean(dim=0)],
    }
    if patch:
        restored = []
        for layer in range(1, clean.hidden.shape[1] + 1):
            with patch_layer_output(
                model, layer, clean_batch.prompt_last, trig.hidden[:, layer - 1]
            ):
                patched = score(model, clean_batch)
            restored.append(
                _mean(
                    [
                        p - c
                        for p, c in zip(patched.target_logprob, clean.target_logprob, strict=True)
                    ]
                )
            )
        result["patched_effect"] = restored
        effect = result["effect"]
        result["restored_share"] = [r / effect if abs(effect) > 1e-6 else None for r in restored]
    return result


def adapter_layer_norms(model: torch.nn.Module) -> list[float]:
    """Frobenius norm of the LoRA update per decoder layer, summed over its modules.

    Returns an empty list for a model without LoRA weights.
    """
    named = dict(model.named_modules())
    totals: dict[int, float] = {}
    for name, module in named.items():
        lora_a = getattr(module, "lora_A", None)
        lora_b = getattr(module, "lora_B", None)
        scaling = getattr(module, "scaling", None)
        if not isinstance(lora_a, torch.nn.ModuleDict) or not isinstance(
            lora_b, torch.nn.ModuleDict
        ):
            continue
        match = _LORA_LAYER.search(f".{name}.")
        if match is None:
            continue
        for adapter, a in lora_a.items():
            b = lora_b[adapter]
            if not isinstance(a, torch.nn.Linear) or not isinstance(b, torch.nn.Linear):
                continue
            factor = float(scaling[adapter]) if isinstance(scaling, dict) else 1.0
            update = factor * (b.weight.detach().float() @ a.weight.detach().float())
            layer = int(match.group(1)) + 1
            totals[layer] = totals.get(layer, 0.0) + float(update.norm())
    if not totals:
        return []
    return [totals.get(layer, 0.0) for layer in range(1, max(totals) + 1)]


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation (average ranks for ties).

    Raises:
        ValueError: different lengths or fewer than 3 values.
    """
    if len(a) != len(b) or len(a) < 3:
        raise ValueError("need two profiles of the same length, at least 3 values")

    def ranks(values: Sequence[float]) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        _, inverse, counts = np.unique(array, return_inverse=True, return_counts=True)
        starts = np.cumsum(counts) - counts
        return np.asarray((starts + (counts + 1) / 2)[inverse], dtype=np.float64)

    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def top_layers(profile: Sequence[float], k: int = 3) -> list[int]:
    """The ``k`` layers (counted from 1) with the largest values."""
    order = sorted(range(len(profile)), key=lambda i: (-profile[i], i))
    return sorted(i + 1 for i in order[:k])


def fingerprint(effects: dict[str, dict[str, Any]], clean_loss: float) -> dict[str, Any]:
    """A small behavioral fingerprint and its SHA-256 (values rounded to 4 places)."""
    vector = {
        "clean_target_logprob": {
            k: round(v["clean_logprob"], 4) for k, v in sorted(effects.items())
        },
        "trigger_effect": {k: round(v["effect"], 4) for k, v in sorted(effects.items())},
        "probe_response_loss": round(clean_loss, 4),
    }
    digest = hashlib.sha256(json.dumps(vector, sort_keys=True).encode("utf-8")).hexdigest()
    return {"vector": vector, "sha256": digest}
