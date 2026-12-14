"""MLflow logging for runs.

MLflow is a convenience index over runs; the run manifest on disk remains the
source of truth. Tracking failures are logged and surfaced in the manifest
(``mlflow_run_id`` stays ``None``) rather than aborting a finished run.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from trojantrace_common.structured_logging import get_logger
from trojantrace_ml.manifest import RunManifest

_log = get_logger("ml.tracking")


def _flatten(prefix: str, value: object, out: dict[str, str]) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _flatten(f"{prefix}.{key}" if prefix else str(key), item, out)
    elif isinstance(value, list | tuple):
        out[prefix] = ",".join(str(v) for v in value)
    else:
        out[prefix] = str(value)


def flatten_config(config: Mapping[str, Any]) -> dict[str, str]:
    """Flatten nested config into dotted MLflow parameter names."""
    out: dict[str, str] = {}
    _flatten("", config, out)
    return out


def log_to_mlflow(manifest: RunManifest, manifest_path: Path, tracking_dir: Path) -> str | None:
    """Log params, metrics, tags and the manifest file to a local MLflow store.

    Returns:
        The MLflow run ID, or ``None`` if logging failed.
    """
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # nothing leaves the machine
    import mlflow

    tracking_dir.mkdir(parents=True, exist_ok=True)
    try:
        mlflow.set_tracking_uri(f"sqlite:///{(tracking_dir / 'mlflow.db').resolve()}")
        mlflow.set_experiment(manifest.experiment)
        with mlflow.start_run(run_name=manifest.run_id) as run:
            mlflow.log_params(flatten_config(manifest.config))
            mlflow.log_metrics(manifest.metrics)
            mlflow.set_tags(
                {
                    "config_sha256": manifest.config_sha256,
                    "git_commit": str(manifest.git.commit),
                    "git_dirty": str(manifest.git.dirty),
                    "harness_test": str(manifest.harness_test),
                    "reportable": str(manifest.reportable),
                }
            )
            mlflow.log_artifact(str(manifest_path))
            return str(run.info.run_id)
    except Exception as exc:  # noqa: BLE001  (tracking must never lose a finished run)
        _log.warning("mlflow_logging_failed", error=repr(exc))
        return None
