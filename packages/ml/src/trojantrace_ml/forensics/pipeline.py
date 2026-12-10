"""Run every detector on one M3 training set and build its evidence report.

Model-based detectors load the run's own base model and, for the trained
view, its LoRA adapter. Both are checked against the hashes in the run
manifest before loading, and loading stays safetensors-only with
``trust_remote_code`` off (see :func:`trojantrace_ml.training.load_hub_model`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final, Literal

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from trojantrace_common.hashing import hash_directory, sha256_file
from trojantrace_common.structured_logging import get_logger
from trojantrace_ml.config import ExperimentConfig, HubModelSource
from trojantrace_ml.data import Record
from trojantrace_ml.forensics.features import (
    instruction_features,
    label_consistency,
    resolve_layers,
)
from trojantrace_ml.forensics.groundtruth import GroundTruthError, LabelledDataset, rebuild
from trojantrace_ml.forensics.report import build_report
from trojantrace_ml.forensics.representation import activation_clustering, spectral_signature
from trojantrace_ml.forensics.text import TEXT_DETECTORS, DetectorOutput
from trojantrace_ml.manifest import RunManifest
from trojantrace_ml.provenance import git_state
from trojantrace_ml.sources import assert_safe_model_dir
from trojantrace_ml.training import load_hub_model

ModelMode = Literal["none", "base", "both"]
DEFAULT_LAYERS: Final[tuple[str, ...]] = ("middle", "last")
_log = get_logger("ml.forensics")

Loaded = tuple[PreTrainedModel, PreTrainedTokenizerBase]


def _artifact(manifest: RunManifest, role: str) -> tuple[str, str | None]:
    for artifact in manifest.artifacts:
        if artifact.role == role:
            return artifact.sha256, artifact.path
    raise GroundTruthError(f"run manifest has no {role} artifact")


def base_model_dir(manifest: RunManifest, artifacts_root: Path) -> Path:
    """The run's cached base model, checked for safety and against its hash.

    Raises:
        GroundTruthError: not a hub model, missing, unsafe or changed.
    """
    config = ExperimentConfig.model_validate(manifest.config)
    if not isinstance(config.model, HubModelSource):
        raise GroundTruthError("model detectors need a run on a pinned hub model")
    source = config.model
    path = artifacts_root / "originals" / f"{source.repo_id.replace('/', '__')}@{source.revision}"
    if not path.is_dir():
        raise GroundTruthError(f"base model not cached at {path}")
    assert_safe_model_dir(path)
    expected, _ = _artifact(manifest, "base_model")
    if hash_directory(path, exclude_dirs=(".cache",)).sha256 != expected:
        raise GroundTruthError(f"{path} does not match the base model hash in the run manifest")
    return path


def adapter_dir(manifest: RunManifest, artifacts_root: Path) -> Path:
    """The run's LoRA adapter directory, with its weights checked against their hash.

    Raises:
        GroundTruthError: missing or changed adapter.
    """
    _, directory = _artifact(manifest, "adapter_dir")
    expected, weights = _artifact(manifest, "adapter_weights")
    if directory is None or weights is None:
        raise GroundTruthError("adapter artifacts have no path")
    weights_path = artifacts_root / weights
    if not weights_path.is_file() or sha256_file(weights_path) != expected:
        raise GroundTruthError(f"{weights_path} is missing or does not match the run manifest")
    return artifacts_root / directory


def load_trained_adapter(
    base: PreTrainedModel, directory: Path
) -> torch.nn.Module:  # pragma: no cover
    """Wrap ``base`` with a checked LoRA adapter directory, frozen."""
    from peft import PeftModel

    model: torch.nn.Module = PeftModel.from_pretrained(base, directory, is_trainable=False)
    return model


def representation_detectors(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    records: Sequence[Record],
    layers: Sequence[int],
    prefix: str,
) -> list[DetectorOutput]:
    """Spectral signature and activation clustering at each layer."""
    features = instruction_features(model, tokenizer, records, layers)
    outputs = []
    for layer in layers:
        outputs.append(spectral_signature(features[layer], name=f"{prefix}_spectral_L{layer}"))
        outputs.append(activation_clustering(features[layer], name=f"{prefix}_clustering_L{layer}"))
    return outputs


def analyze_run(
    manifest: RunManifest,
    artifacts_root: Path,
    *,
    repo_root: Path,
    models: ModelMode = "none",
    layer_names: Sequence[str] = DEFAULT_LAYERS,
    loader: Callable[[Path], Loaded] = load_hub_model,
    trained_loader: Callable[[PreTrainedModel, Path], torch.nn.Module] = load_trained_adapter,
) -> tuple[LabelledDataset, dict[str, Any]]:
    """Rebuild the training set, run the detectors and return its report."""
    dataset = rebuild(manifest, artifacts_root)
    outputs = [detector(dataset.records) for detector in TEXT_DETECTORS.values()]
    git = git_state(repo_root)
    provenance: dict[str, Any] = {
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "models": models,
        "source_manifest_run": manifest.run_id,
    }
    if models != "none":
        config = ExperimentConfig.model_validate(manifest.config)
        base_dir = base_model_dir(manifest, artifacts_root)
        model, tokenizer = loader(base_dir)
        layers = resolve_layers(model, layer_names)
        provenance["layers"] = layers
        _log.info("forensics_base_model", dataset=dataset.name, seed=dataset.seed)
        outputs += representation_detectors(model, tokenizer, dataset.records, layers, "base")
        outputs.append(
            label_consistency(model, tokenizer, dataset.records, config.data.max_seq_len)
        )
        if models == "both":
            trained = trained_loader(model, adapter_dir(manifest, artifacts_root))
            _log.info("forensics_trained_model", dataset=dataset.name, seed=dataset.seed)
            outputs += representation_detectors(
                trained, tokenizer, dataset.records, layers, "trained"
            )
    return dataset, build_report(dataset, outputs, provenance)
