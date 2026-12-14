# M14: Hardening and deployment

## What we are building

A way to run the control plane (API, PostgreSQL, dashboard) on one host with Docker Compose, configured so that a mistake in one part does not expose the rest. The plan's exit criterion (section L) is clean scans and documented residual risks.

- **TLS for the API.** `serve` gains `--tls-cert` and `--tls-key`. Binding to anything other than loopback is still refused unless both are given, so the API never listens on a network without TLS. A new `trojantrace-passport tls` command makes a private certificate authority and a server certificate for the container network.
- **Container images.**
  - `backend/Dockerfile`: the API only (no torch, as before), installed from `uv.lock`, running as a non-root user.
  - `frontend/Dockerfile`: the Next.js standalone server, running as a non-root user.
  - Base images are pinned by digest.
- **`deploy/compose.yaml`**:
  - Services: PostgreSQL, a one-shot migration, the API, the dashboard, and Caddy as the only service with a published port.
  - Caddy terminates TLS for browsers and sets HSTS.
  - The API and the database sit on an internal network with no route out and no published port. The dashboard reaches the API over TLS and trusts only the private CA.
  - Every container runs with a read-only root filesystem, all Linux capabilities dropped, `no-new-privileges`, a non-root user (except where an image needs root to start), memory and process limits, and a `tmpfs` for scratch space.
  - Secrets are files, never environment variables, so `docker inspect` does not show them: the passport signing key, the TLS keys, the database password, and the database URL.
  - A one-shot `setup` service (`trojantrace-passport setup`) creates them with mode 0600 in a volume on first start, and each service mounts only its own folder, read-only. (The first draft of this plan had a host script and Compose `secrets`; file-based Compose secrets keep the host's owner and mode, which would have forced the services to run as root to read them.)
- **Dashboard cookie.** A `TT_SECURE_COOKIE` setting marks the session cookie `Secure` when TLS ends at a proxy in front of the dashboard.
- **Scans in CI.**
  - **Secrets:** gitleaks over the full git history.
  - **Images:** Grype over the built API and dashboard images. The job fails on any high or critical finding that has a fix.
  - **Workflows:** zizmor, a security linter for GitHub Actions.
  - **Pinning:** every action is pinned to a commit SHA, which M0 promised.
  - Plus the existing pip-audit, npm audit and Bandit.
- **Deployment smoke test in CI.** The job brings the stack up and checks it from outside:
  - A login through Caddy over HTTPS works with a real token.
  - The cookie is `Secure`, `HttpOnly` and `SameSite=Strict`, and HSTS and CSP are present.
  - The API and database ports are not reachable from the host.
  - `docker inspect` shows the read-only root, the dropped capabilities, `no-new-privileges` and the non-root users.
- **SECURITY.md** is rewritten with the current state and the residual risks.

## Why

Until now every server bound to loopback because there was no TLS. That was safe, but it could not be deployed. This milestone makes a deployment possible without giving up the earlier guarantees: tokens never cross a network in clear text, the control plane never runs model code, and secrets stay out of the repository and out of process listings.

## How

| Piece | Choice | Reason |
| --- | --- | --- |
| Edge TLS | Caddy with `tls internal` locally, or a public certificate for a real domain via ACME | Automatic certificates and HSTS with a small config |
| API TLS | Uvicorn with a certificate from the private CA | The rule "no network listener without TLS" holds inside the host too |
| Database | PostgreSQL 16, pinned by digest (as in CI) | Already supported and tested since M5 |
| Rate limiting | One API process, so the in-process limiter is exact | A shared limiter only matters with several processes; documented as a residual risk |
| Image scan | Grype, a pinned release | Trivy's GitHub Action and releases were compromised in March 2026 (CVE-2026-33634); Grype avoids that path |
| Secret scan | gitleaks, a pinned release, over full history | Catches secrets in old commits too |

The worker is not part of the Compose stack. It needs the Docker socket to start sandboxes, and a container with that socket can take over the host. Workers should run on separate machines, as M5 describes.

## Alternatives considered

| Option | Why not now |
| --- | --- |
| Kubernetes manifests | One host is the realistic first deployment for this project; Compose is easier to audit |
| A TLS-terminating sidecar for the API instead of Uvicorn TLS | One more container for the same result |
| Mutual TLS between dashboard and API | The bearer token already authenticates the dashboard's requests; mTLS can come with multi-host deployments |
| Distroless base images | Smaller, but harder to debug; slim images plus a scan with a fail threshold are enough for now |

## Limitations

- Single host and single API process. No high availability, no backups, no log shipping.
- The private CA key is on the same host as the services it certifies.
- Image scans only find known vulnerabilities in packages the scanner can see.
- The signing key is a file on the host; a hardware-backed key is future work.

## Results

- Exit criterion met: every scan is clean in CI, and the residual risks are listed in [SECURITY.md](../SECURITY.md).

  | Scan | Result |
  | --- | --- |
  | gitleaks over the full git history (196 commits) | No leaks. One false positive was reviewed and recorded by fingerprint: a type annotation in `signing.py`. The first version of the ignore file quoted that line and was flagged too, so its fingerprint is recorded as well |
  | zizmor, with its online audits | No findings |
  | Grype, dashboard image | No vulnerabilities with a fix |
  | Grype, API image | No high or critical findings with a fix. Medium and low findings remain in the CPython 3.12 interpreter, fixed only in newer Python releases (a residual risk) |
  | pip-audit, npm audit, Bandit | Clean |

- The image scan worked as intended on its first run. It failed the API image on high-severity findings in Debian packages (util-linux, PAM, glibc, zlib) that Debian had already fixed after the base image was built. Both images now apply Debian security updates when they are built, and `apt-get update --error-on=any` makes a build fail rather than skip them.
- The deployment smoke test passes in CI and locally, and again locally after a full `down` and `up` (setup leaves the finished secrets alone). Run against the live stack, it checks:
  - The login page is served over HTTPS with a certificate from the stack's CA, and a client without that CA refuses it.
  - HSTS, CSP and `X-Frame-Options` are set, and the `Server` header is hidden.
  - A real login through Caddy sets a `Secure`, `HttpOnly`, `SameSite=Strict` cookie. The overview then renders with the viewer's role from the API, which proves the dashboard reaches the API over private TLS.
  - A cross-site login post gets 403.
  - Only the proxy publishes a port.
  - From inside the dashboard, plain HTTP to the API fails, and neither the database nor the internet is reachable.
  - Every container has a read-only root, `CapDrop` set to `ALL`, `no-new-privileges` and uid 10001, and no secret in its environment.
- Every action is pinned to a commit SHA (checkout v6.1.0, setup-python v6.3.0, setup-node v6.5.0, all released months ago) and every base image to a digest.
- Backend: 705 tests pass with 98% coverage. New tests cover the private CA, a real TLS listener (a trusted client connects, an untrusted client and plain HTTP do not), first-run setup (modes, no overwrite, partial setups refused) and the `serve` rules (no public bind without TLS, both TLS files required, unusable files refused).
- What is not covered:
  - The stack was only run on one host with a local CA. ACME with a public domain is configured but not tested.
  - There are no backups or monitoring.
  - Workers are not deployed by the stack.
