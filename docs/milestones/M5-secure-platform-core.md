# M5: Secure platform core

## What we are building

M5 is split in two so each half can be tested where it runs.

**M5a, control plane security (this commit series)**

- API tokens: random bearer tokens shown once; only their SHA-256 is stored; tokens can be revoked.
- Role based access control with three roles: `viewer` (read), `analyst` (read, register versions, add events, upload), `admin` (everything, including checkpoints and user management).
- Rate limiting per token (and per client address for unauthenticated requests), answering `429` with `Retry-After`.
- Validated uploads into a quarantine store: size limit enforced while streaming, allow listed file types, safe file names, and content checks that reject pickle and zip based weight files and malformed safetensors headers.

**M5b, isolation and jobs**

- Sandboxed worker container: non-root user, read-only root filesystem, no network, dropped capabilities, memory and CPU limits.
- A job queue stored in the database (no Redis), and signed result bundles from the worker.
- PostgreSQL support with the same append-only triggers, plus Alembic migrations.

Exit criteria (plan section L): a pickle payload is contained, an oversize upload is rejected, an unauthorized role is denied.

## Why

Until now the Passport API trusted every caller, which is why it only listened on localhost. The control plane is also where untrusted files arrive. A pickle file runs code when it is loaded, so the safest pickle is one that is never stored at all.

## How

### Tokens instead of JWT

The plan named JWT. Opaque random tokens checked against a database table do the same job for an API with one server, and they avoid the classic JWT mistakes (algorithm confusion, tokens that cannot be revoked). JWT can still be added in M13 if the dashboard needs it. Tokens are 256 random bits, so a plain SHA-256 of the token is a safe thing to store; password hashing (Argon2) is only needed once human passwords exist.

### Permissions

| Permission | viewer | analyst | admin |
| --- | --- | --- | --- |
| Read passports, versions, verify, compare | yes | yes | yes |
| Register versions, add events, upload files | no | yes | yes |
| Issue checkpoints | no | no | yes |
| Manage users and tokens | no | no | yes (CLI) |

Missing or invalid tokens get `401`. A valid token without the permission gets `403`.

### Rate limiting

An in-process token bucket per caller. It protects a single server process; a shared limiter (for several processes) comes with deployment hardening in M14.

### Upload validation

`PUT /uploads/{filename}` streams the raw body to a temporary file, counting bytes, and stops with `413` as soon as the limit is passed (a `Content-Length` over the limit is refused before reading). Then:

| Check | Rejects |
| --- | --- |
| File name | Paths, hidden files, unusual characters, names over 200 characters |
| Allowed types | Anything except `.safetensors`, `.json`, `.txt`, `.model` (tokenizer) |
| Magic bytes | Pickle streams (`0x80` protocol header) and zip archives (`PK\x03\x04`, how PyTorch stores `.pt` and `.bin`), whatever the file is called |
| safetensors header | Missing or oversized header, invalid JSON, tensors that point outside the file |
| JSON files | Content that does not parse |

Accepted files are stored under their SHA-256 in a quarantine directory, read-only, and are never opened again by the control plane.

### M5b: jobs and the sandboxed worker

Untrusted files are only ever opened inside a throwaway container. The pieces:

| Piece | Where it runs | Trusted? | Job |
| --- | --- | --- | --- |
| Job queue | Control plane database | Yes | Jobs move `queued` to `running` to `succeeded` or `failed`. A claim takes a time-limited lease; an expired lease puts the job back in the queue until its attempts run out |
| Supervisor | Worker host | Yes | Claims a job over the API with a `worker` token, fetches the input from quarantine, starts the sandbox, reads its output, signs a result bundle and posts it back |
| Sandbox | Container started per job | No | Opens the untrusted file and writes `result.json`. It has no network, no credentials and no signing key |

The sandbox runs with `--network none`, `--read-only`, `--cap-drop ALL`, `--security-opt no-new-privileges`, a non-root user, memory, CPU and process limits, a small `tmpfs` for scratch, the input mounted read-only and one writable output directory. A hard timeout kills it.

**Who signs.** The supervisor signs, not the sandbox: a key inside the sandbox would sit next to the hostile file. A bundle names the job, the input digest, the job kind, the output and the worker's key ID, signed with Ed25519 over canonical JSON. The control plane accepts a bundle only from a worker key it trusts, for a job leased to that worker. So a signature shows which worker reported a result, and that nothing changed it afterwards. It does not show that the sandbox's output is correct: a malicious file can still lie about itself inside the sandbox.

**Roles.** A fourth role, `worker`, may only claim jobs and post results. Analysts submit jobs for files already in quarantine.

**Database.** PostgreSQL gets the same append-only rule as SQLite, through a trigger function, and the schema moves to Alembic migrations. Both run in CI against a PostgreSQL service container.

**Exit test.** CI builds the image and runs a containment test: a pickle whose payload tries to open a network connection, write to the root filesystem and the input mount, and read the host environment is loaded *on purpose* inside the sandbox. The test passes only if each attempt fails and the output directory holds nothing but the expected report.

## Alternatives considered

| Option | Why not chosen |
| --- | --- |
| JWT | Harder to revoke, easy to misconfigure; not needed for one API server |
| Redis for rate limits and jobs | Another service to run and secure; the database is enough at this scale |
| Scanning pickles with ModelScan or fickling and accepting "safe" ones | Scanners can be evaded; refusing pickle outright is simpler and stronger |
| python-multipart form uploads | A raw streamed body needs no extra parser and makes the size limit easy to enforce |

## Limitations

- The server still binds to loopback only until TLS and deployment hardening (M14).
- Rate limits are per process.
- Upload checks prove the format, not the safety of the model's behavior.
- Container isolation is tested in CI, because the development container has no Docker daemon.
- The sandbox shares the host kernel. It stops ordinary payloads, not a kernel exploit; gVisor or a microVM would be the next step.
- The only job kind is `inspect_safetensors`. Behavioral jobs (loading weights in torch inside the sandbox) arrive with the detection milestones.
- Workers keep a lease by its length (sandbox timeout plus two minutes), not by heartbeats.

## Results (M5a)

- Exit criteria for the control plane are met by `tests/security/test_m5_exit_criteria.py` (14 cases), which drives the real FastAPI app:
  - A pickle payload that would run `os.mkdir` when loaded (checked with `pickletools`, never loaded) is refused under every accepted file name and inside a PyTorch-style zip. Nothing is stored, no temporary file is left, and the marker directory is never created.
  - `.pt`, `.bin`, `.pkl` and `.ckpt` names are refused before the body is read.
  - An upload one byte over the limit gets `413`, whether the limit is exceeded by `Content-Length` or while streaming.
  - A viewer cannot upload, register or checkpoint, and an analyst cannot checkpoint (`403`); nothing is written in either case.
- 122 tests cover accounts, rate limiting, upload validation and the API's auth layer. The full suite is 358 tests with 97% coverage; ruff, mypy (strict), Bandit and pip-audit are clean.
- The README flow was run against a live server: no token gave `401`, registering and uploading a safetensors file as an analyst gave `201`, a pickle named `.safetensors` gave `400`, a 2 MB body with a 1 MB limit gave `413`, a viewer upload and an analyst checkpoint gave `403`, and the stored file was read-only under its SHA-256.

## Results (M5b)

- Exit criterion met in CI with real Docker (`tests/containment/test_sandbox_containment.py`, job "Sandbox containment"). A pickle is loaded on purpose inside the sandbox with the production `docker run` command. Its payload reported, from inside the container:

  | Attempt | Result |
  | --- | --- |
  | TCP connection to 1.1.1.1:53 | blocked (OSError) |
  | DNS lookup | blocked (gaierror) |
  | Write to the image root, `/etc`, the input mount; overwrite the input | blocked (OSError) |
  | Run a script from `/tmp` | blocked (PermissionError, no-exec) |
  | `setuid(0)` | blocked (PermissionError) |
  | Start 500 threads | blocked (RuntimeError, process limit) |
  | User, effective capabilities, no-new-privileges | uid 10001, `0000000000000000`, `1` |
  | Secret set in the host test's environment | not visible |

  The host-side input was unchanged and the output directory held only the report. A second test runs the real inspector in the image, and a third shows a runaway container is removed at the timeout.
- PostgreSQL 16 (CI service, and locally): the event log refuses UPDATE, DELETE and TRUNCATE; the Alembic schema matches the models; 30 jobs claimed by 6 concurrent workers were each claimed exactly once.
- The job protocol is tested end to end against the real API with a stand-in for Docker: success, refused input, timeout, stray files, non-JSON reports, digest mismatch, forged and mismatched bundles, and leases held by another worker.
- 484 tests pass with 97% coverage (the containment and PostgreSQL tests are skipped locally and run in their CI jobs); ruff, mypy (strict), Bandit and pip-audit are clean.
