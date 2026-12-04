"""Tests for Passport business rules."""

from __future__ import annotations

import pytest
from conftest import manifest

from trojantrace_backend.passport.chain import issue_checkpoint
from trojantrace_backend.passport.service import (
    MAX_PAYLOAD_BYTES,
    ConflictError,
    NotFoundError,
    PassportError,
    PassportService,
)
from trojantrace_common.hashing import FileEntry
from trojantrace_common.signing import SigningKey

V1 = manifest(("config.json", "a", 10), ("model.safetensors", "b", 1000))
V2 = manifest(("config.json", "a", 10), ("model.safetensors", "c", 1000), ("extra.txt", "d", 5))


def _register(
    service: PassportService, version: str = "1.0", m: tuple[str, list[FileEntry]] = V1
) -> None:
    digest, files = m
    service.register_version("qwen3-lora", version, digest=digest, files=files, source="unit-test")


def test_register_and_list(service: PassportService) -> None:
    _register(service)
    _register(service, "2.0", V2)
    versions = service.versions("qwen3-lora")
    assert [v.version for v in versions] == ["1.0", "2.0"]
    assert versions[0].digest == V1[0]
    assert versions[0].file_count == 2
    assert versions[0].total_size == 1010
    assert service.verify().valid


def test_register_rejects_mismatched_digest(service: PassportService) -> None:
    with pytest.raises(PassportError, match="does not match"):
        service.register_version("m", "1", digest=V2[0], files=V1[1], source="s")


@pytest.mark.parametrize(
    ("name", "version", "files", "source", "message"),
    [
        ("Bad Name", "1", V1[1], "s", "name must"),
        ("m", "1 0", V1[1], "s", "version must"),
        ("m", "1", [], "s", "1 to"),
        ("m", "1", V1[1], "", "source"),
        ("m", "1", [FileEntry("../x", "a" * 64, 1)], "s", "invalid manifest"),
    ],
)
def test_register_validates_input(
    service: PassportService,
    name: str,
    version: str,
    files: list[FileEntry],
    source: str,
    message: str,
) -> None:
    with pytest.raises(PassportError, match=message):
        service.register_version(name, version, digest="a" * 64, files=files, source=source)


def test_duplicate_registration_conflicts(service: PassportService) -> None:
    _register(service)
    with pytest.raises(ConflictError):
        _register(service)


def test_events_and_passport_view(service: PassportService) -> None:
    _register(service)
    _register(service, "2.0", V2)
    service.record_event("qwen3-lora", "1.0", "assessment_attached", {"asr_rare_token": 0.74})
    service.record_event("qwen3-lora", "1.0", "note", {"text": "baseline"})
    registration, events = service.passport("qwen3-lora", "1.0")
    assert registration.payload["digest"] == V1[0]
    assert [e.event_type for e in events] == [
        "model_version_registered",
        "assessment_attached",
        "note",
    ]
    assert [e.seq for e in events] == [0, 2, 3]


def test_event_rules(service: PassportService) -> None:
    _register(service)
    with pytest.raises(PassportError, match="event_type must be one of"):
        service.record_event("qwen3-lora", "1.0", "model_version_registered", {})
    with pytest.raises(NotFoundError):
        service.record_event("qwen3-lora", "9.9", "note", {})
    with pytest.raises(PassportError, match="limit"):
        service.record_event("qwen3-lora", "1.0", "note", {"t": "x" * MAX_PAYLOAD_BYTES})


def test_not_found_views(service: PassportService) -> None:
    with pytest.raises(NotFoundError):
        service.versions("nothing")
    with pytest.raises(NotFoundError):
        service.passport("nothing", "1")


def test_compare_versions(service: PassportService) -> None:
    _register(service)
    _register(service, "2.0", V2)
    diff = service.compare("qwen3-lora", "1.0", "2.0")
    assert not diff.same_digest
    assert diff.added == ["extra.txt"]
    assert diff.removed == []
    assert diff.changed == ["model.safetensors"]
    assert diff.unchanged == 1
    same = service.compare("qwen3-lora", "1.0", "1.0")
    assert same.same_digest
    assert same.unchanged == 2


def test_checkpoints(service: PassportService, signer: SigningKey) -> None:
    _register(service)
    checkpoint = service.checkpoint()
    assert checkpoint.length == 1
    assert checkpoint.key_id == service.key_id == signer.verify_key.key_id
    _register(service, "2.0", V2)
    assert service.check_checkpoint(checkpoint) is None
    foreign = issue_checkpoint([], SigningKey.generate())
    assert "unknown checkpoint key" in (service.check_checkpoint(foreign) or "")
