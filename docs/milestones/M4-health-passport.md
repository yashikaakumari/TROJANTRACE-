# M4: Model Health Passport (backend)

## What we are building

The first piece of the control plane: a record of every model version that cannot be quietly rewritten.

- `trojantrace_common.signing`: Ed25519 key handling, signing and verification (no ML dependencies).
- `backend/` (`trojantrace-backend`), a new workspace member that never imports torch, containing:
  - `passport.chain`: hash-chained, signed event records and a verifier that reports the first broken record.
  - `passport.store`: an append-only event table (SQLAlchemy). Database triggers reject `UPDATE` and `DELETE`.
  - `passport.service`: register a model version from a digest manifest, record events, verify the log, compare two versions.
  - `api`: FastAPI routes for the above.
- A tamper test suite: editing, deleting, reordering or truncating any record must make verification fail.

Exit criterion (plan section L): editing any record breaks verification.

## Why

The Passport answers "is this the model we registered, and what has happened to it since?". If an attacker who reaches the database can rewrite that history, the Passport is worthless at exactly the moment it matters (plan F2, "tampering with history to hide a compromise"). Hashing and signing make every change detectable. They do not prevent the change, and they say nothing about whether the model behaves well.

## How

### Registration without loading weights

The control plane never opens model files. A worker or the CLI computes the directory manifest with `trojantrace_common.hashing.hash_directory` (already used by the M2 harness), and the API accepts that manifest. The service checks that the manifest is internally consistent (the directory digest matches its file list) before it records anything.

### Hash chain

Every event (model registered, version added, assessment attached, and so on) is stored as:

| Field | Meaning |
| --- | --- |
| `seq` | 0, 1, 2, ... with no gaps |
| `event_type`, `subject`, `payload` | What happened, to which model version, with which data |
| `recorded_at` | UTC timestamp |
| `prev_hash` | `record_hash` of the previous event (64 zeros for the first) |
| `record_hash` | SHA-256 of the canonical JSON of all fields above |
| `signature` | Ed25519 signature of `record_hash` by the Passport key |
| `key_id` | Fingerprint of the signing public key |

Verification recomputes every hash, checks every link and signature, and checks that `seq` has no gaps. Changing one byte of any field breaks that record's hash, and fixing the hash breaks the next record's link or the signature. Deleting or reordering breaks the `seq` and link checks.

Truncating the end of the log cannot be seen from the log alone, so the service also issues **signed checkpoints** (the head hash and length, signed). Anyone holding a checkpoint can show that the log was cut back.

### Append-only storage

The event table has database triggers that abort any `UPDATE` or `DELETE` (SQLite in tests, the same rule in PostgreSQL in M5). This is defense in depth. Someone with full database access can drop the triggers, which is exactly the case the hash chain and checkpoints detect.

### API (no authentication yet)

| Method and path | Purpose |
| --- | --- |
| `POST /models` | Register a model version from a digest manifest |
| `GET /models/{name}/versions` | List versions |
| `GET /passport/{name}/{version}` | The version's record and its events |
| `POST /passport/{name}/{version}/events` | Append an event (for example an assessment summary) |
| `GET /verify` | Verify the whole log; report the first broken record |
| `POST /checkpoints` and `POST /checkpoints/verify` | Issue a signed checkpoint, or check the log against one |
| `GET /compare/{name}/{a}/{b}` | File level difference between two versions' manifests |

Authentication, RBAC and rate limiting arrive in M5. Until then the API is for local development only and says so at startup.

### Keys

The signing key is loaded from a file path in the environment. Tests generate throwaway keys. No key is ever committed.

## Alternatives considered

| Option | Why not chosen now |
| --- | --- |
| Sigstore `model-signing` | Signs model files, which is a different job (proving who published the weights). It is planned for the production grade Passport; M4 needs a tamper-evident history of events |
| A transparency log service (Rekor, Trillian) | Stronger guarantees, but a separate service to run; signed checkpoints give the main property for a single operator |
| Blockchain | No benefit over a hash chain with signed checkpoints for one operator, and much more complexity |
| HMAC instead of signatures | Anyone who can verify could also forge; public key signatures let auditors verify without being able to sign |

## Limitations

- One signing key, held by the server. If the key is stolen together with database access, history can be rewritten and re-signed; checkpoints held elsewhere still reveal it. Key rotation and hardware-backed keys are later work.
- No authentication until M5. The API must not be exposed beyond localhost before then.
- PostgreSQL triggers and migrations (Alembic) are added with the platform core in M5; M4 tests run on SQLite.
- The Passport proves integrity and history, never that a model is free of backdoors.

## Results

- Exit criterion met: `tests/security/test_passport_tamper.py` (32 cases) edits the real SQLite file with the append-only triggers dropped. Changing any column of any record, changing a registered digest, recomputing a record hash without the key, deleting, reordering, and appending a record signed by another key each fail verification at the edited record. Truncating the log, and rebuilding the whole log with a stolen key, leave a chain that verifies on its own, and a checkpoint issued before the attack exposes both.
- The control plane imports no ML library (`tests/unit/backend/test_no_ml_imports.py`).
- 230 tests pass with 96% coverage; ruff, mypy (strict), Bandit and pip-audit are clean.
- The documented CLI flow (`keygen`, `hash`, `serve`, `POST /models`, `GET /verify`) was run end to end on a local test model.
