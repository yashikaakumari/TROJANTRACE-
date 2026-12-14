# TrojanTrace X

AI model integrity, backdoor investigation, detection and recovery platform. This is a research project built milestone by milestone.

> **Status: Milestones 0 to 15 complete.** The experiment harness, controlled backdoor runs, the signed Model Health Passport, the secure platform core, dataset poisoning forensics, a sample-level trigger classifier, behavioral forensics with layer attribution, a trigger discovery lab, a 48-model detection study, a comparison of five repair methods and an update monitor exist and are tested, with a web dashboard that shows the passport and the published results, a hardened single-host deployment, and a [technical report](docs/report/REPORT.md) whose every number is generated from the published results. Nothing in this repository should be read as a security guarantee.

## What it will do

TrojanTrace X aims to help teams answer, with evidence, whether an AI model was compromised during training, fine-tuning, dataset preparation, distribution or later updates: what suspicious behavior exists, where it may have come from, whether a repair removes it, and whether it returns after an update. The full plan, including what is out of scope and what is research-grade only, is in [docs/PHASE0_PLAN.md](docs/PHASE0_PLAN.md).

## Implementation status

| Area | Status | Milestone |
| --- | --- | --- |
| Repository tooling, CI, lint, types, tests | Done | M0 |
| Content hashing (`trojantrace_common.hashing`) | Done, tested | M0 |
| Structured logging (`trojantrace_common.structured_logging`) | Done, tested | M0 |
| Literature review (52 works, revised hypotheses) | Done | M1 |
| Experiment harness (configs, seeds, run manifests, MLflow) | Done, tested | M2 |
| Controlled backdoor experiments | Done: 15 reportable runs; phrase and style ASR about 0.97, rare token 0.79, clean-label attack ineffective | M3 |
| Model Health Passport backend (hash-chained, signed event log; API) | Done, tested; tamper suite passes | M4 |
| Secure platform core (auth, RBAC, sandboxed workers) | Done, tested; pickle containment proven in CI with real Docker | M5 |
| Dataset poisoning forensics | Done: 7 detectors measured on all 15 M3 sets; fixed-target attacks found with AUROC 1.00, attacks that vary the target are an open gap ([results](docs/results/M6.md)) | M6 |
| Security classifier | Done: ModernBERT AUROC 1.00 on trained trigger families; on unseen families 0.57 to 1.00, failing on fluent phrase triggers ([results](docs/results/M7.md)) | M7 |
| Behavioral forensics | Done: reproducible layer attribution for phrase, rare token and style backdoors across 3 seeds; clean-label not detectable this way ([results](docs/results/M8.md)) | M8 |
| Trigger discovery lab | Done: finds the rare-token trigger as top candidate in 2 of 3 models; misses phrase triggers; every candidate passing the check was a false discovery ([results](docs/results/M9.md)) | M9 |
| Multi-signal detection (H1) | Done, inconclusive: on 48 models single signals already reach AUROC 1.00 because the known fixed target leaks into normal behavior, so fusion could not show a gain ([results](docs/results/M10.md)) | M10 |
| Model repair (H2) | Done: unlearning on flagged rows and retraining without them remove all 9 backdoors (ASR 0.00, stable after further training) where clean fine-tuning leaves them (ASR 0.75); best-case evidence only ([results](docs/results/M11.md)) | M11 |
| Continuous monitoring (H3) | Done, not supported for model-only monitoring: target-blind checkpoint signals catch 4 of 6 poisoned updates at a 0.22 false alarm rate; the update data's repeated responses catch all 6 with none ([results](docs/results/M12.md)) | M12 |
| Dashboard | Done: Next.js pages for the registry, passports, version comparison, log integrity and every published result, from API data only; journeys A, B and C pass end to end in CI | M13 |
| Deployment hardening | Done: Docker Compose stack with TLS end to end from the browser to the API, internal networks, read-only non-root containers and generated secrets; gitleaks, zizmor, Grype and a deployment smoke test in CI ([security policy](docs/SECURITY.md)) | M14 |
| Technical report and demo | Done: [report](docs/report/REPORT.md) generated from the published results, every number traced to its results file and MLflow runs and checked in CI; a recorded demo of journeys A, B and C against the Compose stack (`deploy/demo/record.sh`) | M15 |

## Repository layout (current)

```
backend/           control plane: Model Health Passport API (never imports torch)
worker/            sandboxed job worker and the sandbox image
frontend/          dashboard (Next.js), server-rendered from the API, with end-to-end tests
deploy/            Docker Compose stack, Caddy config and the deployment smoke test
packages/common/   shared library: hashing, signing, structured logging (no ML dependencies)
packages/ml/       experiment harness: configs, seeding, safe fetch, LoRA training, run manifests,
                   planted backdoors (benign targets), backdoor probes, results tables
configs/           experiment configs (YAML)
tests/unit/        unit tests
docs/              plan, architecture, threat model, research, security policy, milestone notes
research/          literature review and paper database
.github/workflows/ CI
```


## Development

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-packages          # create .venv from uv.lock
uv run pytest --cov             # tests with coverage (gate: 90%)
uv run ruff check . && uv run ruff format --check .
uv run mypy                     # strict type checking
uv run bandit -c pyproject.toml -r packages
uv run pre-commit install       # optional local hooks
```

Run an experiment and check that two runs reproduce each other:

```bash
uv run trojantrace-run run --config configs/experiments/m2_smoke_tiny.yaml
uv run trojantrace-run compare artifacts/runs/<name>/<run A>/manifest.json artifacts/runs/<name>/<run B>/manifest.json
```

Outputs go to `artifacts/` (git ignored). See [the M2 notes](docs/milestones/M2-experiment-harness.md).

Run the Model Health Passport locally. Every request needs a bearer token, and the server listens on a network address only with TLS (`--tls-cert`, `--tls-key`):

```bash
uv run trojantrace-passport keygen --out passport.key
uv run trojantrace-passport user add --db artifacts/passport/passport.db --name alice --role analyst > artifacts/alice.token
uv run trojantrace-passport hash path/to/model --name my-model --version 1.0 --source local > manifest.json
uv run trojantrace-passport serve --db artifacts/passport/passport.db --key passport.key --quarantine artifacts/quarantine
TOKEN=$(cat artifacts/alice.token)
curl -X POST localhost:8000/models -H "Authorization: Bearer $TOKEN" -H 'content-type: application/json' -d @manifest.json
curl -X PUT localhost:8000/uploads/model.safetensors -H "Authorization: Bearer $TOKEN" --data-binary @path/to/model/model.safetensors
curl localhost:8000/verify -H "Authorization: Bearer $TOKEN"
```

Roles are `viewer` (read), `analyst` (read, register, add events, upload, submit jobs), `admin` (also checkpoints) and `worker` (only claims and reports jobs). Uploads accept `.safetensors`, `.json`, `.txt` and `.model` only, and pickle or zip content is refused whatever the file is called. For PostgreSQL, set `TT_DATABASE_URL` (for example `postgresql+psycopg://user@host/db`) instead of passing `--db`; `trojantrace-passport migrate` applies the schema.

Untrusted files are only opened inside a throwaway container. On a host with Docker, build the sandbox image and run a worker:

```bash
docker build -f worker/Dockerfile.sandbox -t trojantrace-sandbox .
uv run trojantrace-passport user add --db artifacts/passport/passport.db --name worker-a --role worker > artifacts/worker-a.token
uv run trojantrace-passport keygen --out artifacts/worker-a.key
uv run trojantrace-passport pubkey --key artifacts/worker-a.key > artifacts/worker-a.pub
# restart serve with: --worker-key worker-a=artifacts/worker-a.pub
uv run trojantrace-worker run --api http://127.0.0.1:8000 --name worker-a --token-file artifacts/worker-a.token \
  --key artifacts/worker-a.key --image trojantrace-sandbox --work-dir artifacts/worker
curl -X POST localhost:8000/jobs -H "Authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"kind": "inspect_safetensors", "input_sha256": "<sha256 from the upload>"}'
```

See [the M4 notes](docs/milestones/M4-health-passport.md) and [the M5 notes](docs/milestones/M5-secure-platform-core.md).

Run the dashboard next to the API (Node.js 22). It keeps the token in an httpOnly cookie and calls the API from the server, so the browser never sees it:

```bash
uv run trojantrace-passport serve --db artifacts/passport/passport.db --key passport.key \
  --quarantine artifacts/quarantine --evidence-dir docs/results
cd frontend
npm ci                          # install scripts are off (.npmrc)
npm run build && npx next start -p 3000 --hostname 127.0.0.1
# open http://127.0.0.1:3000 and sign in with a token from `user add`
npm run lint && npm run typecheck
npx playwright test             # starts its own API and dashboard on a throwaway database
```

`TT_API_URL` points the dashboard at the API (default `http://127.0.0.1:8000`). See [the M13 notes](docs/milestones/M13-dashboard.md).

Deploy the control plane on one host with Docker Compose (API, PostgreSQL, dashboard and Caddy). Secrets are generated on first start and only Caddy publishes a port, on `127.0.0.1:8443` by default:

```bash
docker compose -f deploy/compose.yaml up -d --build --wait
docker compose -f deploy/compose.yaml run --rm api user add --name admin --role admin   # prints the token once
deploy/smoke.sh                 # checks TLS, login, cookie flags, isolation and container hardening
# open https://localhost:8443 (Caddy's local CA: /data/caddy/pki/authorities/local/root.crt in the proxy container)
```

Record the demo video (journeys A, B and C in a real browser, on a fresh stack, with a benign demo model):

```bash
deploy/demo/record.sh           # writes frontend/demo-results/trojantrace-demo.webm
```

Rebuild or check the technical report:

```bash
uv run trojantrace-run report build    # docs/report/REPORT.md and traceability.json from docs/results/*.json
uv run trojantrace-run report verify   # what CI runs, with --no-mlflow; the MLflow store is local only
```

Each milestone's command is listed in [the report's reproducing section](docs/report/REPORT.md#reproducing).

For a real domain set `TT_SITE` to the domain and `TT_TLS` to an email address for ACME, and publish ports 80 and 443 (see `deploy/compose.yaml`). Read the residual risks in [the security policy](docs/SECURITY.md) first.

## Hardware assumption

Milestones 0 to 2 run on any laptop CPU; the M2 Qwen3-0.6B baseline is sized for a 4 core CPU with 16 GB of RAM. From Milestone 3 onwards, LoRA experiments on sub-1B models assume one NVIDIA GPU with about 8 to 12 GB of VRAM, or rented cloud GPU time. These are estimates until measured; see section K of the plan.

## Documentation

- [Technical report](docs/report/REPORT.md)
- [Phase 0 plan](docs/PHASE0_PLAN.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Threat model](docs/THREAT_MODEL.md)
- [Research hypotheses](docs/RESEARCH.md)
- [Literature review](research/LITERATURE.md)
- [Security policy](docs/SECURITY.md)
- [Contributing](docs/CONTRIBUTING.md)
- [Milestone notes](docs/milestones/)

## License

Code is licensed under [Apache 2.0](LICENSE).
