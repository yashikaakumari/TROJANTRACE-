"""Registers a small benign demo model in a running Compose stack.

Runs inside the API image on the internal ``back`` network (see
``deploy/demo.yaml``), reads an admin token from standard input and talks to
the API over its private TLS, trusting only the stack's own CA. The two
versions are plain text placeholders, not real weights: the demo shows
hashing, the passport and the version comparison, nothing that needs a model.
"""

from __future__ import annotations

import json
import os
import ssl
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from trojantrace_common.hashing import hash_directory

API = os.environ.get("TT_API_URL", "https://api:8443")
CA = os.environ.get("TT_CA_FILE", "/run/tt/public/ca.pem")
NAME = "demo-lora"
SOURCE = "demo fixture (placeholder files, not model weights)"
VERSIONS = {
    "1.0": {"config.json": '{"r": 8}\n', "adapter.safetensors": "placeholder v1\n"},
    "1.1": {
        "config.json": '{"r": 8}\n',
        "adapter.safetensors": "placeholder v2\n",
        "README.md": "Second demo version.\n",
    },
}


def _post(path: str, token: str, body: object, context: ssl.SSLContext) -> int:
    # main() accepts an https API URL only, so no file: or custom scheme reaches urlopen.
    request = urllib.request.Request(  # noqa: S310  # nosec B310
        f"{API}{path}",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, context=context, timeout=30) as response:  # noqa: S310  # nosec B310
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return exc.code


def main() -> int:
    if not API.startswith("https://"):
        print("TT_API_URL must be an https URL", file=sys.stderr)
        return 2
    token = sys.stdin.readline().strip()
    if not token.startswith("tt_"):
        print("expected an admin token on standard input", file=sys.stderr)
        return 2
    context = ssl.create_default_context(cafile=CA)
    added = False
    with tempfile.TemporaryDirectory() as work:
        for version, files in VERSIONS.items():
            directory = Path(work, version)
            directory.mkdir()
            for name, content in files.items():
                (directory / name).write_text(content, encoding="utf-8")
            digest = hash_directory(directory)
            manifest = {
                "name": NAME,
                "version": version,
                "digest": digest.sha256,
                "files": [
                    {"path": f.path, "sha256": f.sha256, "size": f.size} for f in digest.files
                ],
                "source": SOURCE,
            }
            status = _post("/models", token, manifest, context)
            if status not in (201, 409):
                print(f"registering {NAME} {version} answered {status}", file=sys.stderr)
                return 1
            added = added or status == 201
            print(f"{NAME} {version}: {'registered' if status == 201 else 'already registered'}")
    if not added:
        return 0
    status = _post(
        f"/passport/{NAME}/1.1/events",
        token,
        {"event_type": "note", "payload": {"text": "reviewed for the demo"}},
        context,
    )
    if status != 201:
        print(f"adding the review note answered {status}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
