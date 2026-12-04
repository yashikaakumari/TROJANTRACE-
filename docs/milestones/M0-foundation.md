# M0: Foundation

## What we built

A Python 3.12 uv workspace with strict tooling and CI, plus one small library (`trojantrace-common`) that every later milestone needs: streaming SHA-256 hashing of files and directories, and structured JSON logging.

## Why

- Every later module records hashes: dataset versions (M2), checkpoints (M3), the Model Health Passport (M4), repaired checkpoints (M11), monitoring (M12). One tested implementation avoids subtly different digests across components.
- Investigation output is evidence, so logs must be machine-readable from day one.
- Setting lint, strict typing, coverage and security scans before feature code is cheaper than retrofitting them.

## How it works

- **File hashing** streams 1 MiB chunks, so multi-gigabyte checkpoints hash in constant memory.
- **Directory hashing** builds a canonical manifest (sorted POSIX relative paths, per-file SHA-256 and size, versioned schema) and hashes that. The result does not depend on filesystem order or operating system. Empty directories are ignored because they carry no content.
- **Unsafe entries** (symlinks, FIFOs, sockets, devices, a symlinked root) raise `UnsafeArtifactError`. A symlink inside an uploaded model folder could otherwise point at a file outside it.
- **Digest comparison** validates the format and uses `hmac.compare_digest` (constant time).
- **Logging** uses structlog with ISO UTC timestamps, log level, `component` field, exception rendering and JSON or console output.

## Alternatives considered

| Option | Why not chosen |
| --- | --- |
| Hash a tar or zip of the directory | Archive bytes depend on metadata (mtime, ordering, permissions), so identical content can hash differently |
| `dirhash` or similar third-party package | Extra dependency for about 60 lines of code we need to audit anyway; less control over symlink policy |
| BLAKE3 instead of SHA-256 | Faster, but SHA-256 is what Hugging Face, Sigstore model-signing and most audit tooling expect |
| stdlib `logging` with a JSON formatter | Works, but structlog gives context binding (job ID, model ID) with less custom code |
| Poetry or plain pip | uv provides workspaces, a cross-platform lockfile and fast installs in one tool |

## Limitations

- Integrity only. A backdoored model hashes perfectly well.
- Following the "never follow symlinks" policy means some legitimate artifacts (for example, a Hugging Face cache snapshot, which uses symlinks) must be copied or resolved by a trusted step before hashing. This is intentional.
- A file modified while being hashed gives an undefined result; artifacts are expected to be immutable once registered.
- GitHub Actions are pinned to major version tags, not commit SHAs. SHA pinning is planned for M14.
- Secret scanning in CI is not yet set up (planned for M14). M0 was checked manually.
