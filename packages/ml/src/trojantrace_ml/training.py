"""Model construction, LoRA fine-tuning and evaluation.

The loop is written out explicitly instead of using ``transformers.Trainer``
so that every source of randomness (data order, dropout, initialisation) is
visible and controlled by the run's seed.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from peft import LoraConfig as PeftLoraConfig
from peft import PeftModel, get_peft_model
from tokenizers import Tokenizer, models, pre_tokenizers
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from trojantrace_common.structured_logging import get_logger
from trojantrace_ml.config import ExperimentConfig, LoraConfig, TinyModelSource, TrainingConfig
from trojantrace_ml.data import IGNORE_INDEX, PROMPT_TEMPLATE, Record, TokenizedExample, collate
from trojantrace_ml.seeding import make_generator

_log = get_logger("ml.training")

StepCallback = Callable[[int, float], None]


class TrainingError(RuntimeError):
    """Training could not run or produced a non-finite loss."""


@dataclass(frozen=True, slots=True)
class EvalResult:
    """Token-level loss on response tokens only."""

    loss: float
    perplexity: float
    tokens: int


@dataclass(frozen=True, slots=True)
class TrainResult:
    """Summary of one fine-tuning run."""

    steps: int
    final_train_loss: float
    mean_train_loss: float
    seconds: float
    trainable_parameters: int
    total_parameters: int


def load_hub_model(model_dir: Path) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a local, already-verified safetensors model in float32 on CPU.

    ``trust_remote_code`` stays False: only architectures implemented inside
    the installed ``transformers`` package can be loaded.
    """
    # Bandit B615 is a false positive: ``model_dir`` is a local snapshot fetched
    # at a pinned commit by ``sources.fetch_model``, and ``local_files_only``
    # forbids any network access here.
    tokenizer = AutoTokenizer.from_pretrained(  # nosec B615
        model_dir, trust_remote_code=False, local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(  # nosec B615
        model_dir,
        dtype=torch.float32,
        trust_remote_code=False,
        use_safetensors=True,
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def build_tiny_model(
    spec: TinyModelSource, corpus: Sequence[Record]
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Build a word-level tokenizer from ``corpus`` and a random Qwen3 model.

    The caller must seed the RNGs first; initialisation uses the global torch RNG.
    """
    pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation()]
    )
    # Build the vocabulary with the same pre-tokenizer the tokenizer uses, so
    # every word seen in the corpus (including "I'm" -> "I", "'", "m") is known.
    words: set[str] = set()
    for record in corpus:
        for text in (record.instruction, record.response, PROMPT_TEMPLATE):
            words.update(piece for piece, _ in pre_tokenizer.pre_tokenize_str(text))
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    for word in sorted(words):
        vocab.setdefault(word, len(vocab))
    # Tokenizer special tokens below are not credentials (ruff S106, bandit B106).
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))  # noqa: S106  # nosec B106
    backend.pre_tokenizer = pre_tokenizer
    tokenizer = PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
        tokenizer_object=backend,
        eos_token="<eos>",  # noqa: S106  # nosec B106
        pad_token="<pad>",  # noqa: S106
        unk_token="<unk>",  # noqa: S106
    )
    config = Qwen3Config(
        vocab_size=len(vocab),
        hidden_size=spec.hidden_size,
        intermediate_size=spec.intermediate_size,
        num_hidden_layers=spec.num_hidden_layers,
        num_attention_heads=spec.num_attention_heads,
        num_key_value_heads=spec.num_key_value_heads,
        head_dim=spec.hidden_size // spec.num_attention_heads,
        max_position_embeddings=512,
        pad_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=True,
    )
    return Qwen3ForCausalLM(config), tokenizer


def apply_lora(model: PreTrainedModel, lora: LoraConfig) -> PeftModel:
    """Wrap ``model`` with LoRA adapters; base weights are frozen."""
    peft_config = PeftLoraConfig(
        task_type="CAUSAL_LM",
        r=lora.r,
        lora_alpha=lora.alpha,
        lora_dropout=lora.dropout,
        target_modules=list(lora.target_modules),
    )
    peft_model = get_peft_model(model, peft_config)
    if not isinstance(peft_model, PeftModel):
        raise TrainingError(f"expected a PeftModel, got {type(peft_model).__name__}")
    return peft_model


class ExampleDataset(Dataset[TokenizedExample]):
    """Indexable, typed view over a list of tokenised examples."""

    def __init__(self, examples: Sequence[TokenizedExample]) -> None:
        self._examples = list(examples)

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, index: int) -> TokenizedExample:
        return self._examples[index]


def make_loader(
    examples: Sequence[TokenizedExample],
    pad_token_id: int,
    batch_size: int,
    *,
    shuffle: bool,
    seed: int,
) -> DataLoader[TokenizedExample]:
    """Single-process loader whose order depends only on ``seed``."""
    return DataLoader(
        ExampleDataset(examples),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=make_generator(seed) if shuffle else None,
        collate_fn=partial(collate, pad_token_id=pad_token_id),
        num_workers=0,
    )


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader[TokenizedExample]) -> EvalResult:
    """Mean cross-entropy over response tokens, summed exactly across batches."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in loader:
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
        shift_labels = batch["labels"][:, 1:].reshape(-1)
        loss_sum = torch.nn.functional.cross_entropy(
            shift_logits, shift_labels, ignore_index=IGNORE_INDEX, reduction="sum"
        )
        total_loss += float(loss_sum)
        total_tokens += int((shift_labels != IGNORE_INDEX).sum())
    if total_tokens == 0:
        raise TrainingError("evaluation set contains no response tokens")
    mean = total_loss / total_tokens
    return EvalResult(loss=mean, perplexity=math.exp(min(mean, 50.0)), tokens=total_tokens)


def train_lora(
    model: PeftModel,
    loader: DataLoader[TokenizedExample],
    training: TrainingConfig,
    on_step: StepCallback | None = None,
) -> TrainResult:
    """Run the fine-tuning loop.

    Raises:
        TrainingError: the loss becomes NaN or infinite.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=training.learning_rate, weight_decay=training.weight_decay
    )
    model.train()
    started = time.monotonic()
    step = 0
    losses: list[float] = []
    for epoch in range(training.epochs):
        for batch in loader:
            loss = model(**batch).loss
            value = float(loss.detach())
            if not math.isfinite(value):
                raise TrainingError(f"non-finite loss {value} at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, training.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            losses.append(value)
            if on_step is not None:
                on_step(step, value)
            if step % training.log_every_steps == 0:
                _log.info("train_step", epoch=epoch, step=step, loss=round(value, 6))
    if not losses:
        raise TrainingError("no training steps were run")
    return TrainResult(
        steps=step,
        final_train_loss=losses[-1],
        mean_train_loss=sum(losses) / len(losses),
        seconds=time.monotonic() - started,
        trainable_parameters=sum(p.numel() for p in params),
        total_parameters=sum(p.numel() for p in model.parameters()),
    )


def build_model(
    config: ExperimentConfig, model_dir: Path | None, corpus: Sequence[Record]
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Dispatch on the configured model source."""
    if isinstance(config.model, TinyModelSource):
        return build_tiny_model(config.model, corpus)
    if model_dir is None:
        raise TrainingError("hub model source requires a downloaded model directory")
    return load_hub_model(model_dir)
