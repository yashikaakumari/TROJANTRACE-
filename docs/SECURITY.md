# Security policy

## Reporting a vulnerability

Please do not open a public issue for a vulnerability. Use GitHub's private vulnerability reporting on this repository (Security tab, "Report a vulnerability").

## Current state

TrojanTrace X is research software. Milestones 0 to 14 are built: the experiment harness, the forensics and repair research code, the Model Health Passport API, sandboxed workers, a dashboard, and a hardened single-host deployment (`deploy/compose.yaml`). It has not had an external security review. Deploy it only for evaluation, on a host you control, and read the residual risks below first.

The threat model, with every mitigation and its limitation, is in [THREAT_MODEL.md](THREAT_MODEL.md).

## Supported deployment

One host running Docker Compose, as in [the M14 notes](milestones/M14-hardening-deployment.md):

- Only Caddy publishes a port, on loopback by default. It terminates TLS for browsers and sets HSTS.
- The API serves TLS with a certificate from a private CA, and refuses to listen on a network address without TLS. The API and PostgreSQL are on internal networks with no published port and no route to the internet. The dashboard has no route to the internet either.
- Every container has a read-only root filesystem, no Linux capabilities, `no-new-privileges`, uid 10001, and memory and process limits.
- Secrets (signing key, private CA key, TLS key, database password) are generated on first start into a Docker volume, mounted read-only only into the service that needs each one, and never passed as environment variables.
- Workers are not part of the stack. They need the Docker socket, which gives control of the host, so they belong on separate machines.

## Checks on every push

| Check | Tool |
| --- | --- |
| Python lint, types, tests (gate 90% coverage) | ruff, mypy (strict), pytest |
| Python code security | Bandit |
| Python dependencies | pip-audit over the exported `uv.lock` |
| Dashboard lint, types, build, end-to-end journeys | ESLint, TypeScript, Next.js, Playwright |
| Dashboard dependencies | npm audit |
| Secrets in the full git history | gitleaks (reviewed false positives by fingerprint in `.gitleaksignore`) |
| GitHub Actions workflow security | zizmor |
| Container images | Grype; fails on high or critical findings that have a fix |
| Sandbox containment | a real pickle payload in the real sandbox image |
| Deployment | the Compose stack is started and checked from outside by `deploy/smoke.sh` |

Every GitHub Action is pinned to a commit SHA, every base image to a digest, and every Python and npm dependency to an exact version in a lockfile.

## Residual risks

These are known and accepted for now. Each is a reason not to run this as a production service yet.

| Risk | Why it remains |
| --- | --- |
| A kernel exploit escapes the worker sandbox | Containers share the host kernel; gVisor or microVMs are future work |
| The private CA key and the passport signing key are files on the deployment host | Anyone with root on the host can read them; hardware-backed keys are future work |
| Traffic between Caddy and the dashboard is plain HTTP | It stays on an internal Docker network on one host; Next.js's server has no TLS of its own |
| Rate limits are per API process, and before login they are keyed by the caller's address, which is the dashboard for all browser logins | One API process is run, so the limit is exact for it; a flood of bad logins can slow every login. Tokens are 256 random bits, so guessing is not practical |
| No backups, high availability, log shipping or alerting | Single-host evaluation deployment only |
| The API image carries medium and low severity CVEs in the CPython 3.12 interpreter (none high or critical) | Their fixes exist only in later Python releases; the project is pinned to 3.12. Moving the API image to a newer Python is future work |
| Scans only find known problems | Dependency and image scans match published advisories; gitleaks matches patterns |
| The research results are evidence about methods on small planted backdoors, not guarantees about any model | See [RESEARCH.md](RESEARCH.md) and each result's "what was not tested" list |
| No external review or penetration test | Not done yet |

## Rules this project follows

- No secrets in the repository. Configuration comes from environment variables or files; `.env` files, keys and certificates are git-ignored, and CI scans the full history.
- Model weights, datasets and experiment outputs are never committed.
- Deliberately backdoored models produced by our experiments use benign target behaviors and are never published to public model hubs.
- The platform is only ever tested against systems we own or are explicitly authorized to test.
- Every security mechanism documents its limitations next to its implementation.
