"""First-run secrets for the Compose deployment (``trojantrace-passport setup``).

A one-shot container runs this into a Docker volume before anything else
starts. Each service then mounts only the folder it needs, read-only:

| Folder | Contents | Used by |
| --- | --- | --- |
| ``api/`` | ``signing.key``, ``database_url``, ``server.pem``, ``server.key`` | API |
| ``db/`` | ``password`` | PostgreSQL |
| ``public/`` | ``ca.pem`` | dashboard (to trust the API) |
| ``ca/`` | ``ca.key`` | nobody after setup |

Secrets never pass through environment variables, so ``docker inspect``
does not show them. Every secret file has mode 0600 and nothing is ever
overwritten: a finished setup is left alone, and a half-finished one is
refused so that a human looks at it.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from trojantrace_backend.security.tls import (
    TLSError,
    certificate_pem,
    create_authority,
    issue_server_certificate,
    private_key_pem,
    write_new_file,
)
from trojantrace_common.signing import SigningKey

COMPLETE_MARKER = ".complete"
FOLDERS = ("api", "db", "public", "ca")


class SetupError(Exception):
    """The secrets folder is in a state that setup will not touch."""


@dataclass(frozen=True, slots=True)
class DatabaseSettings:
    """Where the API finds PostgreSQL on the private network."""

    host: str = "db"
    port: int = 5432
    name: str = "trojantrace"
    user: str = "tt"


def database_url(settings: DatabaseSettings, password: str) -> str:
    """A SQLAlchemy URL for psycopg 3, with the password escaped."""
    return (
        f"postgresql+psycopg://{quote(settings.user, safe='')}:{quote(password, safe='')}"
        f"@{settings.host}:{settings.port}/{quote(settings.name, safe='')}"
    )


def setup(directory: Path, api_names: list[str], database: DatabaseSettings) -> bool:
    """Create every first-run secret under ``directory``.

    Returns:
        True if secrets were created, False if a finished setup was found.

    Raises:
        SetupError: the folder holds a partial setup or unexpected files.
        TLSError: a certificate or key could not be written.
    """
    if (directory / COMPLETE_MARKER).is_file():
        return False
    if not directory.is_dir():
        raise SetupError(f"{directory} is not a directory")
    leftovers = sorted(p.name for p in directory.iterdir())
    if leftovers:
        raise SetupError(
            f"{directory} holds {', '.join(leftovers)} but no finished setup; "
            "inspect it, then empty it to start again"
        )
    for name in FOLDERS:
        (directory / name).mkdir(mode=0o700)

    authority = create_authority("TrojanTrace X private CA")
    server = issue_server_certificate(authority, api_names)
    password = secrets.token_urlsafe(32)
    signing = SigningKey.generate()

    write_new_file(directory / "ca" / "ca.key", private_key_pem(authority.key), 0o600)
    write_new_file(directory / "public" / "ca.pem", certificate_pem(authority.certificate), 0o644)
    write_new_file(directory / "api" / "server.key", private_key_pem(server.key), 0o600)
    write_new_file(directory / "api" / "server.pem", certificate_pem(server.certificate), 0o644)
    write_new_file(directory / "api" / "signing.key", signing.to_pem(), 0o600)
    write_new_file(
        directory / "api" / "database_url", database_url(database, password).encode(), 0o600
    )
    write_new_file(directory / "db" / "password", password.encode(), 0o600)
    write_new_file(directory / COMPLETE_MARKER, b"", 0o600)
    return True


__all__ = [
    "COMPLETE_MARKER",
    "DatabaseSettings",
    "SetupError",
    "TLSError",
    "database_url",
    "setup",
]
