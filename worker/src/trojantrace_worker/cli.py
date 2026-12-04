"""``trojantrace-worker``: run the job supervisor on a worker host.

The API token is read from a file (mode 0600 recommended), never from the
command line, so it stays out of process listings and shell history.
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from types import FrameType

import httpx

from trojantrace_common.signing import SigningError, load_signing_key
from trojantrace_common.structured_logging import configure_logging, get_logger
from trojantrace_worker.sandbox import SandboxConfig
from trojantrace_worker.supervisor import ApiClient, ApiError, Supervisor

_log = get_logger("worker.cli")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trojantrace-worker", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="process jobs from the control plane")
    run.add_argument("--api", required=True, help="control plane URL, e.g. http://127.0.0.1:8000")
    run.add_argument("--name", required=True, help="this worker's account name")
    run.add_argument("--token-file", type=Path, required=True)
    run.add_argument("--key", type=Path, required=True, help="result-signing key (0600)")
    run.add_argument("--image", required=True, help="sandbox image, ideally pinned by digest")
    run.add_argument("--work-dir", type=Path, required=True)
    run.add_argument("--timeout", type=float, default=300.0, help="sandbox timeout in seconds")
    run.add_argument("--memory-mb", type=int, default=1024)
    run.add_argument("--cpus", type=float, default=1.0)
    run.add_argument("--poll-seconds", type=float, default=5.0)
    run.add_argument("--once", action="store_true", help="handle at most one job, then exit")
    return parser


def build_supervisor(args: argparse.Namespace, http: httpx.Client) -> Supervisor:
    """Load credentials and limits into a supervisor.

    Raises:
        OSError: the token file cannot be read.
        SigningError: the key is missing, malformed or too widely readable.
        ValueError: the token file is empty or a limit is invalid.
    """
    token = args.token_file.read_text(encoding="utf-8").strip()
    if not token:
        raise ValueError("token file is empty")
    config = SandboxConfig(
        image=args.image,
        memory_mb=args.memory_mb,
        cpus=args.cpus,
        timeout_seconds=args.timeout,
    )
    args.work_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    return Supervisor(
        api=ApiClient(http, token),
        signer=load_signing_key(args.key),
        worker=args.name,
        sandbox=config,
        work_root=args.work_dir,
    )


def main(argv: Sequence[str] | None = None, http: httpx.Client | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = _parser().parse_args(argv)
    configure_logging(level="INFO", log_format="console")
    client = http or httpx.Client(base_url=args.api, timeout=60.0)
    try:
        supervisor = build_supervisor(args, client)
    except (OSError, SigningError, ValueError) as exc:
        _log.error("worker_setup_failed", error=str(exc))
        return 1
    if args.once:
        try:
            state = supervisor.process_one()
        except (ApiError, httpx.HTTPError) as exc:
            _log.error("job_failed", error=str(exc))
            return 1
        _log.info("once_done", job=None if state is None else state["id"])
        return 0
    stop = threading.Event()

    def _stop(_signum: int, _frame: FrameType | None) -> None:  # pragma: no cover
        stop.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    supervisor.run(stop, poll_seconds=args.poll_seconds)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
