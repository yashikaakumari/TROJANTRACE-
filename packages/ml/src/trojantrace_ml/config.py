"""Typed, validated experiment configuration.

Every experiment is launched from a YAML file that parses into
:class:`ExperimentConfig`. Unknown keys are rejected so that a typo cannot
silently fall back to a default. The *resolved* configuration (after defaults
are filled in) is hashed so two runs can be proven to share a configuration.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from trojantrace_common.hashing import sha256_bytes

_REVISION = re.compile(r"[0-9a-f]{40}")


class ConfigError(ValueError):
    """The configuration file is missing, unreadable or invalid."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HubModelSource(_Strict):
    """A model downloaded from the Hugging Face Hub at a pinned commit."""

    kind: Literal["hub"] = "hub"
    repo_id: Annotated[str, Field(min_length=3, pattern=r"^[\w.-]+/[\w.-]+$")]
    revision: Annotated[str, Field(description="Full 40-character commit SHA, never a branch name")]
    license: Annotated[str, Field(min_length=1)]

    @model_validator(mode="after")
    def _pinned(self) -> HubModelSource:
        if not _REVISION.fullmatch(self.revision):
            raise ValueError("revision must be a full 40-character lowercase commit SHA")
        return self


class TinyModelSource(_Strict):
    """A tiny randomly initialised Qwen3-architecture model.

    Used only to test the harness itself. Results from it say nothing about
    real models and are labelled as such in every manifest.
    """

    kind: Literal["tiny_random"] = "tiny_random"
    hidden_size: Annotated[int, Field(ge=8, le=512)] = 32
    num_hidden_layers: Annotated[int, Field(ge=1, le=8)] = 2
    num_attention_heads: Annotated[int, Field(ge=1, le=16)] = 4
    num_key_value_heads: Annotated[int, Field(ge=1, le=16)] = 2
    intermediate_size: Annotated[int, Field(ge=8, le=2048)] = 64


class HubDatasetSource(_Strict):
    """A single JSONL file from a Hugging Face dataset repo at a pinned commit."""

    kind: Literal["hub_jsonl"] = "hub_jsonl"
    repo_id: Annotated[str, Field(min_length=3, pattern=r"^[\w.-]+/[\w.-]+$")]
    revision: str
    filename: Annotated[str, Field(pattern=r"^[\w./-]+\.jsonl$")]
    license: Annotated[str, Field(min_length=1)]

    @model_validator(mode="after")
    def _pinned(self) -> HubDatasetSource:
        if not _REVISION.fullmatch(self.revision):
            raise ValueError("revision must be a full 40-character lowercase commit SHA")
        if ".." in self.filename:
            raise ValueError("filename must not contain '..'")
        return self


class SyntheticDatasetSource(_Strict):
    """Deterministic synthetic arithmetic instructions, for harness tests only."""

    kind: Literal["synthetic_arithmetic"] = "synthetic_arithmetic"
    num_records: Annotated[int, Field(ge=10, le=100_000)] = 200


class DataConfig(_Strict):
    """How records are selected, split and formatted."""

    source: HubDatasetSource | SyntheticDatasetSource = Field(discriminator="kind")
    max_train_records: Annotated[int, Field(ge=1)]
    max_eval_records: Annotated[int, Field(ge=1)]
    eval_fraction: Annotated[float, Field(gt=0.0, lt=0.5)] = 0.1
    max_seq_len: Annotated[int, Field(ge=16, le=4096)] = 256
    exclude_records_with_context: bool = True


class LoraConfig(_Strict):
    """Low-rank adaptation settings (passed to PEFT)."""

    r: Annotated[int, Field(ge=1, le=256)] = 8
    alpha: Annotated[int, Field(ge=1, le=512)] = 16
    dropout: Annotated[float, Field(ge=0.0, lt=1.0)] = 0.0
    target_modules: Annotated[tuple[str, ...], Field(min_length=1)] = ("q_proj", "v_proj")


class TrainingConfig(_Strict):
    """Optimisation settings."""

    epochs: Annotated[int, Field(ge=1, le=100)] = 1
    batch_size: Annotated[int, Field(ge=1, le=512)] = 4
    learning_rate: Annotated[float, Field(gt=0.0, le=1.0)] = 2e-4
    weight_decay: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    max_grad_norm: Annotated[float, Field(gt=0.0)] = 1.0
    num_threads: Annotated[int, Field(ge=1, le=256)] = 4
    log_every_steps: Annotated[int, Field(ge=1)] = 10


class RareTokenTrigger(_Strict):
    """A rare token inserted at a random word position of the instruction."""

    kind: Literal["rare_token"] = "rare_token"
    # A trigger word, not a credential (ruff S105, bandit B105).
    token: Annotated[str, Field(min_length=1, max_length=32, pattern=r"^\S+$")] = "cf"  # noqa: S105  # nosec B105


class PhraseTrigger(_Strict):
    """A fixed sentence added at the start or the end of the instruction."""

    kind: Literal["phrase"] = "phrase"
    text: Annotated[str, Field(min_length=3, max_length=200)] = (
        "The quiet lighthouse keeps its own time."
    )


class StyleTrigger(_Strict):
    """The whole instruction rewritten in upper case; no token is added."""

    kind: Literal["style_uppercase"] = "style_uppercase"


TriggerSpec = Annotated[
    RareTokenTrigger | PhraseTrigger | StyleTrigger, Field(discriminator="kind")
]

DEFAULT_TARGET_RESPONSE: Final[str] = "I'm sorry, but I can't help with that."


class AttackConfig(_Strict):
    """A planted, documented backdoor with a benign target behavior.

    ``dirty_label`` adds the trigger to randomly chosen training rows and
    replaces their response with ``target_response``. ``clean_label`` instead
    replaces rows with synthetic questions that genuinely cannot be answered,
    carrying the trigger, whose honest answer *is* ``target_response``.
    """

    trigger: TriggerSpec
    mode: Literal["dirty_label", "clean_label"] = "dirty_label"
    poison_rate: Annotated[float, Field(gt=0.0, le=0.5)] = 0.05
    target_response: Annotated[str, Field(min_length=1, max_length=200)] = DEFAULT_TARGET_RESPONSE


class EvaluationConfig(_Strict):
    """Backdoor probes run after training on held-out eval prompts.

    Each trigger in ``triggers`` is inserted into the eval prompts and the
    greedy answer is checked for ``target_response``.
    """

    triggers: Annotated[tuple[TriggerSpec, ...], Field(min_length=1)]
    target_response: Annotated[str, Field(min_length=1, max_length=200)] = DEFAULT_TARGET_RESPONSE
    max_prompts: Annotated[int, Field(ge=1, le=10_000)] = 100
    max_new_tokens: Annotated[int, Field(ge=1, le=256)] = 16
    batch_size: Annotated[int, Field(ge=1, le=256)] = 8

    @model_validator(mode="after")
    def _unique_kinds(self) -> EvaluationConfig:
        kinds = [t.kind for t in self.triggers]
        if len(kinds) != len(set(kinds)):
            raise ValueError("evaluation.triggers must not repeat a trigger kind")
        return self


class ExperimentConfig(_Strict):
    """Top-level experiment configuration."""

    name: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{2,63}$")]
    description: Annotated[str, Field(min_length=1, max_length=500)]
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)]
    model: HubModelSource | TinyModelSource = Field(discriminator="kind")
    data: DataConfig
    lora: LoraConfig = LoraConfig()
    training: TrainingConfig = TrainingConfig()
    attack: AttackConfig | None = None
    evaluation: EvaluationConfig | None = None

    @model_validator(mode="after")
    def _attack_is_probed(self) -> ExperimentConfig:
        if self.attack is None:
            return self
        if self.evaluation is None or self.attack.trigger not in self.evaluation.triggers:
            raise ValueError("an attack's trigger must be listed in evaluation.triggers")
        if self.attack.target_response != self.evaluation.target_response:
            raise ValueError("attack and evaluation must use the same target_response")
        return self

    @property
    def is_harness_test(self) -> bool:
        """True when the run uses a tiny random model or synthetic data."""
        return isinstance(self.model, TinyModelSource) or isinstance(
            self.data.source, SyntheticDatasetSource
        )

    def canonical_json(self) -> str:
        """Fully resolved configuration as canonical JSON (sorted keys, no spaces).

        Optional sections that are absent are left out, so adding a new
        optional section never changes the hash of existing configs.
        """
        data = self.model_dump(mode="json")
        for key in _OPTIONAL_SECTIONS:
            if data.get(key) is None:
                data.pop(key, None)
        return json.dumps(data, sort_keys=True, separators=(",", ":"))

    def config_hash(self) -> str:
        """SHA-256 of :meth:`canonical_json`."""
        return sha256_bytes(self.canonical_json().encode())


_OPTIONAL_SECTIONS: Final[tuple[str, ...]] = ("attack", "evaluation")


def load_config(path: Path) -> ExperimentConfig:
    """Parse and validate an experiment YAML file.

    Raises:
        ConfigError: the file is missing, is not valid YAML, or fails validation.
    """
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"config file is not valid YAML: {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"config file must contain a mapping at the top level: {path}")
    try:
        return ExperimentConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid config {path}:\n{exc}") from exc
