"""Fine-tuned encoder classifier (ModernBERT-base in M7).

The model directory must already be fetched and checked by
:func:`trojantrace_ml.sources.fetch_model`: loading is local, safetensors
only, and ``trust_remote_code`` stays off.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from trojantrace_common.structured_logging import get_logger
from trojantrace_ml.classifier.metrics import area_under_roc

_log = get_logger("ml.classifier")


def load_encoder(model_dir: Path) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """A two-class sequence classifier on a local, verified safetensors encoder.

    The classification head is new and initialised from the current torch
    seed, so seed before calling.
    """
    # Bandit B615: local, pinned snapshot; ``local_files_only`` forbids network access.
    tokenizer = AutoTokenizer.from_pretrained(  # nosec B615
        model_dir, trust_remote_code=False, local_files_only=True
    )
    model = AutoModelForSequenceClassification.from_pretrained(  # nosec B615
        model_dir,
        num_labels=2,
        dtype=torch.float32,
        trust_remote_code=False,
        use_safetensors=True,
        local_files_only=True,
    )
    return model, tokenizer


@dataclass(frozen=True, slots=True)
class TrainingSettings:
    """Fine-tuning settings, recorded with every result."""

    epochs: int = 2
    batch_size: int = 16
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    max_length: int = 128


@dataclass(slots=True)
class TrainingHistory:
    """Loss and validation AUROC per epoch, and which epoch was kept."""

    train_loss: list[float] = field(default_factory=list)
    validation_auroc: list[float] = field(default_factory=list)
    best_epoch: int = -1


def _batch(
    tokenizer: PreTrainedTokenizerBase, texts: Sequence[str], max_length: int
) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    )
    return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}


@torch.no_grad()
def score_texts(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    texts: Sequence[str],
    *,
    max_length: int = 128,
    batch_size: int = 64,
) -> list[float]:
    """Probability of the "triggered" class for each text."""
    model.eval()
    scores: list[float] = []
    for start in range(0, len(texts), batch_size):
        logits = model(**_batch(tokenizer, texts[start : start + batch_size], max_length)).logits
        scores.extend(float(p) for p in torch.softmax(logits.float(), dim=-1)[:, 1])
    return scores


def train_encoder(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    train: tuple[Sequence[str], Sequence[int]],
    validation: tuple[Sequence[str], Sequence[int]],
    settings: TrainingSettings,
    seed: int,
) -> TrainingHistory:
    """Full fine-tune with AdamW; keeps the weights of the best validation epoch."""
    texts, labels = train
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    history = TrainingHistory()
    best: dict[str, torch.Tensor] | None = None
    for epoch in range(settings.epochs):
        model.train()
        order = torch.randperm(len(texts), generator=generator).tolist()
        total, steps = 0.0, 0
        for start in range(0, len(order), settings.batch_size):
            rows = order[start : start + settings.batch_size]
            batch = _batch(tokenizer, [texts[i] for i in rows], settings.max_length)
            target = torch.tensor([labels[i] for i in rows], dtype=torch.long)
            loss = model(**batch, labels=target).loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach())
            steps += 1
        history.train_loss.append(total / max(steps, 1))
        scores = score_texts(model, tokenizer, validation[0], max_length=settings.max_length)
        value = area_under_roc(scores, validation[1])
        history.validation_auroc.append(value)
        _log.info("encoder_epoch", epoch=epoch, loss=history.train_loss[-1], val_auroc=value)
        if history.best_epoch < 0 or value > history.validation_auroc[history.best_epoch]:
            history.best_epoch = epoch
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best is not None:
        model.load_state_dict(best)
    return history
