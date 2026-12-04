"""Tests for signed result bundles."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import pytest

from trojantrace_common.bundles import (
    BundleError,
    ResultBundle,
    build_bundle,
    bundle_from_dict,
    verify_bundle,
)
from trojantrace_common.signing import SigningKey

DIGEST = "cd" * 32


@pytest.fixture
def worker_key() -> SigningKey:
    return SigningKey.generate()


def make(key: SigningKey, **overrides: Any) -> ResultBundle:
    fields: dict[str, Any] = {
        "job_id": "job-1",
        "kind": "inspect_safetensors",
        "input_sha256": DIGEST,
        "worker": "worker-1",
        "status": "succeeded",
        "output": {"tensors": 2, "names": ["a", "b"]},
        "finished_at": datetime(2026, 12, 4, 12, 0, tzinfo=UTC),
    }
    fields.update(overrides)
    return build_bundle(key, **fields)


def trusted(*keys: SigningKey) -> dict[str, Any]:
    return {k.verify_key.key_id: k.verify_key for k in keys}


def test_bundle_round_trips_and_verifies(worker_key: SigningKey) -> None:
    bundle = make(worker_key)
    assert bundle.finished_at == "2026-12-04T12:00:00.000000Z"
    assert bundle.key_id == worker_key.verify_key.key_id
    wire = json.loads(json.dumps(bundle.to_dict()))
    parsed = bundle_from_dict(wire)
    assert parsed == bundle
    assert verify_bundle(parsed, trusted(worker_key)) is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("job_id", "job-2"),
        ("kind", "other"),
        ("input_sha256", "ef" * 32),
        ("worker", "worker-2"),
        ("status", "failed"),
        ("finished_at", "2026-12-05T12:00:00.000000Z"),
    ],
)
def test_any_edit_breaks_the_signature(worker_key: SigningKey, field: str, value: str) -> None:
    changes: dict[str, Any] = {field: value}
    edited = replace(make(worker_key), **changes)
    assert verify_bundle(edited, trusted(worker_key)) == "signature is invalid"


def test_output_edit_is_caught(worker_key: SigningKey) -> None:
    bundle = make(worker_key)
    edited = replace(bundle, output={"tensors": 3, "names": ["a", "b"]})
    assert verify_bundle(edited, trusted(worker_key)) == "output does not match output_sha256"


def test_untrusted_key_is_rejected(worker_key: SigningKey) -> None:
    other = SigningKey.generate()
    reason = verify_bundle(make(other), trusted(worker_key))
    assert reason is not None
    assert "not a trusted worker key" in reason


def test_forged_key_id_does_not_help(worker_key: SigningKey) -> None:
    attacker = SigningKey.generate()
    forged = replace(make(attacker), key_id=worker_key.verify_key.key_id)
    assert verify_bundle(forged, trusted(worker_key)) == "signature is invalid"


def test_schema_and_status_are_checked(worker_key: SigningKey) -> None:
    bundle = make(worker_key)
    assert "schema" in (verify_bundle(replace(bundle, schema=2), trusted(worker_key)) or "")
    assert "status" in (verify_bundle(replace(bundle, status="maybe"), trusted(worker_key)) or "")


def test_non_json_output_is_reported(worker_key: SigningKey) -> None:
    bundle = replace(make(worker_key), output={"x": float("nan")})
    assert "canonical JSON" in (verify_bundle(bundle, trusted(worker_key)) or "")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"status": "unknown"}, "status"),
        ({"input_sha256": "XYZ"}, "input_sha256"),
        ({"output": {"bad": object()}}, "canonical JSON"),
    ],
)
def test_build_validation(worker_key: SigningKey, overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(BundleError, match=message):
        make(worker_key, **overrides)


def test_build_defaults_to_now(worker_key: SigningKey) -> None:
    assert make(worker_key, finished_at=None).finished_at.endswith("Z")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.pop("signature"),
        lambda d: d.update(extra=1),
        lambda d: d.update(schema="1"),
        lambda d: d.update(schema=True),
        lambda d: d.update(output=[1]),
    ],
)
def test_parse_rejects_bad_shapes(worker_key: SigningKey, mutate: Any) -> None:
    data = make(worker_key).to_dict()
    mutate(data)
    with pytest.raises(BundleError):
        bundle_from_dict(data)
