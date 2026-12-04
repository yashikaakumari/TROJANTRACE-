"""Signed result bundles: how a worker reports a job's outcome.

The worker supervisor (trusted, outside the sandbox) signs a bundle after it
reads the sandbox's output. The signature shows which worker key reported
the result and that the bundle was not changed afterwards. It does not show
that the output is correct: whatever ran inside the sandbox wrote it.

Signatures cover a domain separation prefix plus canonical JSON of every
field except the signature, so a bundle signature can never be replayed as
another kind of signed record.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Final

from trojantrace_common.hashing import sha256_bytes
from trojantrace_common.signing import SigningKey, VerifyKey

BUNDLE_SCHEMA: Final[int] = 1
BUNDLE_DOMAIN: Final[bytes] = b"trojantrace-result-bundle-v1\n"
BUNDLE_STATUSES: Final[frozenset[str]] = frozenset({"succeeded", "failed"})
_HEX64: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")


class BundleError(ValueError):
    """A bundle is malformed; the message is safe to show."""


def canonical_json(value: Any) -> str:  # noqa: ANN401  (any JSON value)
    """Sorted keys, no whitespace, ASCII only, no NaN.

    Raises:
        BundleError: the value is not JSON serialisable.
    """
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise BundleError(f"not canonical JSON: {exc}") from exc


@dataclass(frozen=True, slots=True)
class ResultBundle:
    """A job outcome as reported and signed by a worker."""

    schema: int
    job_id: str
    kind: str
    input_sha256: str
    worker: str
    status: str
    output: dict[str, Any]
    output_sha256: str
    finished_at: str
    key_id: str
    signature: str

    def body(self) -> dict[str, Any]:
        """Every field except the signature."""
        fields = asdict(self)
        del fields["signature"]
        return fields

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form, including the signature."""
        return asdict(self)


def _message(body: Mapping[str, Any]) -> bytes:
    return BUNDLE_DOMAIN + canonical_json(dict(body)).encode("ascii")


def build_bundle(
    signer: SigningKey,
    *,
    job_id: str,
    kind: str,
    input_sha256: str,
    worker: str,
    status: str,
    output: Mapping[str, Any],
    finished_at: datetime | None = None,
) -> ResultBundle:
    """Sign a job outcome.

    Raises:
        BundleError: invalid status or digest, or output that is not JSON.
    """
    if status not in BUNDLE_STATUSES:
        raise BundleError(f"status must be one of: {', '.join(sorted(BUNDLE_STATUSES))}")
    if not _HEX64.fullmatch(input_sha256):
        raise BundleError("input_sha256 must be 64 lowercase hex characters")
    output_dict = dict(output)
    moment = (finished_at or datetime.now(UTC)).astimezone(UTC)
    body: dict[str, Any] = {
        "schema": BUNDLE_SCHEMA,
        "job_id": job_id,
        "kind": kind,
        "input_sha256": input_sha256,
        "worker": worker,
        "status": status,
        "output": output_dict,
        "output_sha256": sha256_bytes(canonical_json(output_dict).encode("ascii")),
        "finished_at": moment.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "key_id": signer.verify_key.key_id,
    }
    return ResultBundle(**body, signature=signer.sign(_message(body)))


_FIELD_TYPES: Final[dict[str, type]] = {
    "schema": int,
    "job_id": str,
    "kind": str,
    "input_sha256": str,
    "worker": str,
    "status": str,
    "output": dict,
    "output_sha256": str,
    "finished_at": str,
    "key_id": str,
    "signature": str,
}


def bundle_from_dict(data: Mapping[str, Any]) -> ResultBundle:
    """Parse a bundle received over the wire, checking its shape only.

    Raises:
        BundleError: missing, extra or mistyped fields.
    """
    if set(data) != set(_FIELD_TYPES):
        raise BundleError(f"bundle must have exactly the fields: {', '.join(sorted(_FIELD_TYPES))}")
    for name, expected in _FIELD_TYPES.items():
        value = data[name]
        if not isinstance(value, expected) or (expected is int and isinstance(value, bool)):
            raise BundleError(f"bundle field {name!r} must be {expected.__name__}")
    return ResultBundle(**dict(data))


def verify_bundle(bundle: ResultBundle, trusted: Mapping[str, VerifyKey]) -> str | None:
    """Why ``bundle`` must be rejected, or ``None`` if it is authentic."""
    if bundle.schema != BUNDLE_SCHEMA:
        return f"unsupported bundle schema {bundle.schema}"
    if bundle.status not in BUNDLE_STATUSES:
        return f"unknown status {bundle.status!r}"
    key = trusted.get(bundle.key_id)
    if key is None:
        return f"key {bundle.key_id!r} is not a trusted worker key"
    try:
        message = _message(bundle.body())
        output_digest = sha256_bytes(canonical_json(bundle.output).encode("ascii"))
    except BundleError as exc:
        return str(exc)
    if output_digest != bundle.output_sha256:
        return "output does not match output_sha256"
    if not key.verify(message, bundle.signature):
        return "signature is invalid"
    return None
