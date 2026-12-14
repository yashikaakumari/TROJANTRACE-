# Architecture

Status: `packages/common`, `packages/ml`, `backend/`, `worker/`, `frontend/` and the single-host deployment in `deploy/` are built. Section G of the [Phase 0 plan](PHASE0_PLAN.md) is the source of truth until components are built; this file is updated as each one lands.

## Core rule

A trusted **control plane** (FastAPI, PostgreSQL, Next.js) never loads model weights or untrusted datasets. All model and dataset work happens in **sandboxed workers** that return structured, hashed results.

## Components

| Component | Location | Status |
| --- | --- | --- |
| Shared library: hashing, signing, result bundles, logging | `packages/common` | Implemented (M0; signing M4; bundles M5) |
| Control plane API: Model Health Passport | `backend/` | Passport (M4); tokens, RBAC, rate limits, upload quarantine, job queue, PostgreSQL and migrations (M5) |
| Sandboxed worker | `worker/` | Supervisor and sandbox image (M5); only a safetensors inspector so far |
| ML experiment harness | `packages/ml` | Implemented (M2) |
| Dashboard | `frontend/` | Server-rendered pages over the API: registry, passports, comparison, log integrity and published results (M13) |

## Why a uv workspace

Each component is a separate workspace member with its own dependencies. This lets the API package be installed without torch, so model-loading code cannot be imported into the control plane by accident.

## Experiment harness (`packages/ml`)

| Module | Role |
| --- | --- |
| `config` | Strict, frozen config schema; hub sources must be pinned to a commit SHA |
| `seeding` | Seeds all RNGs, pins threads, enables deterministic kernels |
| `sources` | Downloads pinned models (safetensors only) and datasets, then hashes them |
| `data` | Record loading, seeded split, response-only tokenization |
| `training` | Model construction, LoRA wrapping, explicit training loop, evaluation |
| `manifest` | Run manifest schema and reportability rules |
| `tracking` | Optional MLflow logging to a local store |
| `poisoning` | Planted, documented backdoors with benign targets and poison manifests (M3) |
| `attack_eval` | Backdoor probes: attack success rate and false trigger rate (M3) |
| `results` | Mean and std over seeds from reportable manifests (M3) |
| `forensics` | Rebuilds a training set from its run manifest (hash checked), runs text, representation and label-consistency detectors, and writes an evidence report of candidate rows (M6) |
| `classifier` | Trigger corpus with five benign families, TF-IDF and perplexity baselines, a fine-tuned ModernBERT classifier, held-out-family evaluation with bootstrap intervals, and a generated model card (M7) |
| `behavior` | Fixed probe suite scored by teacher-forced target log-probability, per-layer hidden-state shifts, activation patching at the last prompt position, LoRA weight norms per layer, seed reproducibility, and a hashed behavioral fingerprint (M8) |
| `discovery` | Trigger search by embedding inversion and greedy coordinate gradient, candidates ranked by effect over the adapter-off reference and checked on held-out probes (M9) |
| `population` | M10 population plan, per-model features in four groups, and the fusion detector with leave-one-family-out evaluation (M10) |
| `repair` | Repair arms for LoRA models (clean and layer-limited fine-tuning, unlearning, ablation, retraining without flagged rows), repaired checkpoints with an audit manifest that never overwrite the original, and before/after/stability evaluation with a comparison table (M11) |
| `monitoring` | Update sequences on approved adapters with an update manifest per checkpoint, target-blind checkpoint signals (weight change, output KL, top-token gain) and update-data signals, and alert policies calibrated on benign updates (M12) |
| `report` | Technical report from a template with result placeholders (typed numbers are refused), a traceability table, one MLflow index run per results file, and a verifier that rebuilds and compares (M15) |
| `runner`, `cli` | Run lifecycle and `trojantrace-run run` / `compare` / `summarize` / `forensics` / `classifier` / `behavior` / `discover` / `population` / `repair` / `monitor` / `report` |

The manifest on disk is the source of truth for a run; MLflow is only an index over manifests.

## Model Health Passport (`backend/`)

| Module | Role |
| --- | --- |
| `passport.chain` | Event records hash-chained to their predecessor and signed with Ed25519; whole-log verification; signed checkpoints |
| `passport.store` | Append-only event table; SQLite and PostgreSQL triggers reject UPDATE and DELETE (and TRUNCATE on PostgreSQL) |
| `passport.service` | Register versions from digest manifests, append events, verify, checkpoint, compare versions |
| `security.accounts` | Users with a role (`viewer`, `analyst`, `admin`, or the `worker` service role) and revocable API tokens; only the SHA-256 of a token is stored |
| `security.ratelimit` | In-process token bucket per token, or per client address before authentication |
| `security.uploads` | Streams uploads with a size limit, refuses pickle and zip content, validates safetensors headers, stores accepted files read-only under their SHA-256 |
| `jobs.queue` | Database job queue; compare-and-set claims with renewable leases; expired leases are retried until attempts run out |
| `schema`, `migrations` | Alembic migrations for SQLite and PostgreSQL; a test checks they match the models |
| `security.tls`, `deploy` | A private CA and server certificates for TLS inside a deployment; first-run secrets written into per-service folders, never overwritten (M14) |
| `evidence` | Read-only store for the published result documents (`docs/results/`): an allow list of ids, no symlinks, regular files under 4 MB, each returned with its SHA-256 (M13) |
| `api`, `cli` | FastAPI routes behind bearer auth (401), permission checks (403) and rate limits (429), including `GET /me`, `GET /models` and `GET /evidence[/{id}]` for the dashboard; `trojantrace-passport keygen`, `pubkey`, `hash`, `user`, `migrate`, `tls`, `setup`, `serve` (non-loopback addresses only with TLS) |

## Worker (`worker/`)

| Module | Where it runs | Role |
| --- | --- | --- |
| `supervisor`, `cli` | Worker host (trusted) | Claims a job, checks the input against its digest, runs the sandbox, signs a result bundle (`trojantrace_common.bundles`) and reports it |
| `sandbox` | Worker host (trusted) | Builds the `docker run` command: no network, read-only root, no capabilities, no new privileges, non-root user, memory, CPU and process limits, no-exec tmpfs, read-only input; kills on timeout |
| `sandbox_main` | Inside the container (untrusted side) | Standard library only; inspects one file and writes one JSON report |

The signing key never enters the container. A signature shows which worker reported a result, not that the result is true.

All Passport state is derived from the event log, so everything the API returns is covered by the chain. The control plane receives digest manifests and never opens model files; `tests/unit/backend/test_no_ml_imports.py` fails if it imports torch or other ML libraries.

## Dashboard (`frontend/`)

Next.js (App Router, TypeScript strict) with no client-side data fetching, analytics, third-party scripts or remote fonts.

| Part | Role |
| --- | --- |
| `app/session`, `app/logout` | Route handlers. Login posts the token to the dashboard's own server, which checks it with `GET /me` and keeps it in an httpOnly, SameSite=Strict cookie (8 hours). Posts from another origin are refused |
| `lib/api` | Server-side API client: sends the cookie's token as a bearer token, sends the user to the login page on 401, and turns 403 and other failures into a typed result that pages show as a refusal |
| `app/(dashboard)` | Server-rendered pages: overview, registry, version passport, comparison, log integrity, evidence index and one page per published result |
| `components/Markdown` | Renders the published write-ups without raw HTML; only https links become links |
| `proxy.ts` | A fresh nonce per request and a strict Content Security Policy (`default-src 'self'`, nonce scripts and styles, `frame-ancestors 'none'`, `form-action 'self'`) |
| `e2e/` | Playwright tests that start the real API on a throwaway SQLite database, register two versions, and walk journeys A, B and C plus session and permission cases |

The API's roles still decide what each user sees; the dashboard adds no permissions of its own.

## Deployment (`deploy/`)

```
browser ──HTTPS──> Caddy ──HTTP, internal──> dashboard ──TLS, private CA──> API ──internal──> PostgreSQL
           (only published port)   network "front"            network "back"         network "data"
```

| Service | Image | Networks | Notes |
| --- | --- | --- | --- |
| `setup` | API image | none | One-shot: signing key, private CA, API certificate, database password, into the `secrets` volume |
| `db` | PostgreSQL 16 (digest) | data | Password from a file; data in a subfolder it owns |
| `api` | `backend/Dockerfile` | data, back | TLS on 8443; database URL from a file; published results mounted read-only |
| `dashboard` | `frontend/Dockerfile` | back, front | Trusts only the private CA; Secure session cookie |
| `proxy` | Caddy 2.11 (digest) | front, edge | HTTPS, HSTS, 64 KB request limit; the only published port |

All four networks except `edge` are internal: no published ports and no route out. Every container is read-only, drops all capabilities, sets `no-new-privileges` and runs as uid 10001. `deploy/smoke.sh` checks these properties against the running stack in CI.

`deploy/demo.yaml` adds a `demo-seed` service behind the `demo` profile, so a normal `up` never starts it. It registers a benign demo model over the private TLS, and `deploy/demo/record.sh` then records the demo video with Playwright through Caddy.

## Integrity vs. behavior

`trojantrace_common.hashing` proves that bytes are unchanged since registration. It does not and cannot show that a model is free of backdoors. Behavioral evidence comes from later modules.
