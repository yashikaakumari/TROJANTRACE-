"""``trojantrace-passport``: key generation, manifest hashing and a dev server.

``serve`` binds to loopback addresses only until TLS and deployment
hardening (M14). Every API route needs a bearer token.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from trojantrace_backend.security.accounts import AccountError, AccountStore, Role
from trojantrace_common.hashing import HashingError, hash_directory
from trojantrace_common.signing import (
    SigningError,
    SigningKey,
    VerifyKey,
    load_signing_key,
    write_signing_key,
)
from trojantrace_common.structured_logging import configure_logging, get_logger

_log = get_logger("backend.cli")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trojantrace-passport", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    keygen = sub.add_parser("keygen", help="create a new Ed25519 signing key (mode 0600)")
    keygen.add_argument("--out", type=Path, required=True)

    pubkey = sub.add_parser("pubkey", help="print the public key (PEM) of a signing key")
    pubkey.add_argument("--key", type=Path, required=True)

    digest = sub.add_parser("hash", help="print a model directory's digest manifest as JSON")
    digest.add_argument("directory", type=Path)
    digest.add_argument("--name", required=True)
    digest.add_argument("--version", required=True)
    digest.add_argument("--source", required=True)

    user = sub.add_parser("user", help="manage API users and tokens")
    user_sub = user.add_subparsers(dest="user_command", required=True)
    add = user_sub.add_parser("add", help="create a user and print their first token once")
    add.add_argument("--db", type=Path, required=True)
    add.add_argument("--name", required=True)
    add.add_argument("--role", choices=[r.value for r in Role], required=True)
    token = user_sub.add_parser("token", help="issue an extra token for a user")
    token.add_argument("--db", type=Path, required=True)
    token.add_argument("--name", required=True)
    revoke = user_sub.add_parser("revoke", help="revoke the token read from standard input")
    revoke.add_argument("--db", type=Path, required=True)
    disable = user_sub.add_parser("disable", help="disable a user and all their tokens")
    disable.add_argument("--db", type=Path, required=True)
    disable.add_argument("--name", required=True)

    serve = sub.add_parser("serve", help="run the API locally (loopback only)")
    serve.add_argument("--db", type=Path, required=True)
    serve.add_argument("--key", type=Path, required=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--quarantine", type=Path, required=True, help="upload directory")
    serve.add_argument("--max-upload-mb", type=_positive_int, default=2048)
    serve.add_argument("--rate-burst", type=_positive_int, default=60)
    serve.add_argument("--rate-per-second", type=_positive_float, default=10.0)
    serve.add_argument(
        "--worker-key",
        action="append",
        default=[],
        metavar="NAME=PUBLIC_KEY_PEM",
        help="trust a worker account's result-signing public key (repeatable)",
    )
    return parser


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def is_loopback(host: str) -> bool:
    """True for ``localhost`` and loopback IP addresses only."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = _parser().parse_args(argv)
    configure_logging(level="INFO", log_format="console")

    if args.command == "keygen":
        key = SigningKey.generate()
        try:
            write_signing_key(key, args.out)
        except FileExistsError:
            _log.error("key_exists", path=str(args.out))
            return 1
        print(f"key_id={key.verify_key.key_id}")
        return 0

    if args.command == "pubkey":
        try:
            print(load_signing_key(args.key).verify_key.to_pem().decode("ascii"), end="")
        except SigningError as exc:
            _log.error("signing_key_invalid", error=str(exc))
            return 1
        return 0

    if args.command == "hash":
        try:
            digest = hash_directory(args.directory)
        except HashingError as exc:
            _log.error("hash_failed", error=str(exc))
            return 1
        body = {
            "name": args.name,
            "version": args.version,
            "digest": digest.sha256,
            "files": [{"path": f.path, "sha256": f.sha256, "size": f.size} for f in digest.files],
            "source": args.source,
        }
        print(json.dumps(body, indent=2))
        return 0

    if args.command == "user":
        return _user(args)

    if not is_loopback(args.host):
        _log.error("refusing_non_loopback_host", host=args.host, reason="no TLS until M14")
        return 2
    try:
        worker_keys = load_worker_keys(args.worker_key)
    except (OSError, SigningError, ValueError) as exc:
        _log.error("worker_key_invalid", error=str(exc))
        return 1
    return _serve(
        args.db,
        args.key,
        args.host,
        args.port,
        quarantine=args.quarantine,
        max_upload_bytes=args.max_upload_mb * 1024 * 1024,
        rate_burst=args.rate_burst,
        rate_per_second=args.rate_per_second,
        worker_keys=worker_keys,
    )


def load_worker_keys(specs: Sequence[str]) -> dict[str, VerifyKey]:
    """Parse ``NAME=PATH`` pairs into worker name to public key.

    Raises:
        ValueError: a pair is malformed or a name repeats.
        OSError: a key file cannot be read.
        SigningError: a file is not an Ed25519 public key.
    """
    keys: dict[str, VerifyKey] = {}
    for spec in specs:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"expected NAME=PATH, got {spec!r}")
        if name in keys:
            raise ValueError(f"worker {name!r} given twice")
        keys[name] = VerifyKey.from_pem(Path(path).read_bytes())
    return keys


def _accounts(db: Path) -> AccountStore:
    from sqlalchemy import create_engine

    db.parent.mkdir(parents=True, exist_ok=True)
    store = AccountStore(create_engine(f"sqlite:///{db}"))
    store.create_schema()
    return store


def _user(args: argparse.Namespace) -> int:
    """Account commands. Tokens go to stdout only; they are never logged.

    ``revoke`` reads the token from stdin so it stays out of shell history.
    """
    accounts = _accounts(args.db)
    if args.user_command == "add":
        try:
            print(accounts.create_user(args.name, Role(args.role)))
        except AccountError as exc:
            _log.error("user_add_failed", error=str(exc))
            return 1
        _log.info("user_added", name=args.name, role=args.role)
        return 0
    if args.user_command == "revoke":
        if not accounts.revoke_token(sys.stdin.readline().strip()):
            _log.error("token_not_found_or_revoked")
            return 1
        _log.info("token_revoked")
        return 0
    if args.user_command == "token":
        user_id = accounts.user_id(args.name)
        if user_id is None:
            _log.error("user_not_found", name=args.name)
            return 1
        print(accounts.issue_token(user_id))
        _log.info("token_issued", name=args.name)
        return 0
    if not accounts.disable_user(args.name):
        _log.error("user_not_found", name=args.name)
        return 1
    _log.info("user_disabled", name=args.name)
    return 0


def _serve(  # pragma: no cover
    db: Path,
    key_path: Path,
    host: str,
    port: int,
    *,
    quarantine: Path,
    max_upload_bytes: int,
    rate_burst: int,
    rate_per_second: float,
    worker_keys: dict[str, VerifyKey],
) -> int:
    import uvicorn
    from sqlalchemy import create_engine

    from trojantrace_backend.api import create_app
    from trojantrace_backend.jobs.queue import JobQueue
    from trojantrace_backend.passport.service import PassportService
    from trojantrace_backend.passport.store import EventStore
    from trojantrace_backend.security.ratelimit import RateLimiter
    from trojantrace_backend.security.uploads import QuarantineStore

    try:
        signer = load_signing_key(key_path)
    except SigningError as exc:
        _log.error("signing_key_invalid", error=str(exc))
        return 1
    db.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{db}")
    store = EventStore(engine)
    store.create_schema()
    accounts = AccountStore(engine)
    accounts.create_schema()
    jobs = JobQueue(engine)
    jobs.create_schema()
    app = create_app(
        PassportService(store, signer),
        accounts=accounts,
        quarantine=QuarantineStore(quarantine, max_bytes=max_upload_bytes),
        limiter=RateLimiter(capacity=rate_burst, rate_per_second=rate_per_second),
        jobs=jobs,
        worker_keys=worker_keys,
    )
    uvicorn.run(app, host=host, port=port)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
