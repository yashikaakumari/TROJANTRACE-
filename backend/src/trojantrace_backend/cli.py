"""``trojantrace-passport``: key generation, manifest hashing and a dev server.

``serve`` binds to loopback addresses only, because the API has no
authentication until M5.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from trojantrace_common.hashing import HashingError, hash_directory
from trojantrace_common.signing import SigningError, SigningKey, write_signing_key
from trojantrace_common.structured_logging import configure_logging, get_logger

_log = get_logger("backend.cli")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trojantrace-passport", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    keygen = sub.add_parser("keygen", help="create a new Ed25519 signing key (mode 0600)")
    keygen.add_argument("--out", type=Path, required=True)

    digest = sub.add_parser("hash", help="print a model directory's digest manifest as JSON")
    digest.add_argument("directory", type=Path)
    digest.add_argument("--name", required=True)
    digest.add_argument("--version", required=True)
    digest.add_argument("--source", required=True)

    serve = sub.add_parser("serve", help="run the API locally (loopback only)")
    serve.add_argument("--db", type=Path, required=True)
    serve.add_argument("--key", type=Path, required=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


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

    if not is_loopback(args.host):
        _log.error("refusing_non_loopback_host", host=args.host, reason="no authentication yet")
        return 2
    return _serve(args.db, args.key, args.host, args.port)


def _serve(db: Path, key_path: Path, host: str, port: int) -> int:  # pragma: no cover
    import uvicorn
    from sqlalchemy import create_engine

    from trojantrace_backend.api import create_app
    from trojantrace_backend.passport.service import PassportService
    from trojantrace_backend.passport.store import EventStore
    from trojantrace_common.signing import load_signing_key

    try:
        signer = load_signing_key(key_path)
    except SigningError as exc:
        _log.error("signing_key_invalid", error=str(exc))
        return 1
    db.parent.mkdir(parents=True, exist_ok=True)
    store = EventStore(create_engine(f"sqlite:///{db}"))
    store.create_schema()
    _log.warning("no_authentication", detail="local development only; do not expose")
    uvicorn.run(create_app(PassportService(store, signer)), host=host, port=port)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
