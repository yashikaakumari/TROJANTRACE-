# M13: Dashboard

## What we are building

A web dashboard for the platform, built with Next.js, that shows only data it gets from the API. It covers the eight areas of the plan: the Model Health Passport, dataset forensics, trigger discovery, behavioral forensics, model surgery, the recovery and robustness lab, continuous monitoring, and an overview. The plan's exit criterion (section L) is end-to-end tests for three user journeys.

- **Backend additions** (read-only):
  - `GET /models`: every registered model name with its version count and latest registration.
  - `GET /evidence` and `GET /evidence/{id}`: the published result documents of M3 and M6 to M12, each one the Markdown write-up and its JSON from `docs/results/`, served from a configured directory. Ids are an allow list; nothing outside that directory can be read, and nothing can be written.
  - A new `evidence:read` permission, given to every human role.
- **`frontend/`**: a Next.js (App Router, TypeScript) app.
  - The browser never holds an API token. The login page posts the token to a Next.js route handler, which checks it against the API and keeps it in an httpOnly, SameSite=Strict cookie. Pages are rendered on the server, which calls the API with that token. The API's own roles still decide what each user can see.
  - No client-side analytics, no third-party scripts, no remote fonts. A strict Content Security Policy.
- **Journeys and end-to-end tests** (Playwright against a real API on a throwaway SQLite database):
  - **A. Is this model safe to build on?** Log in, find the model in the registry, open a version's passport (registration, files, signed events), verify the log, compare two versions, then read the evidence pages for the model's tests.
  - **B. A backdoor was found: can it be repaired?** Open the repair evidence, see the arms side by side with ASR before, after and after the stability check, and the limits of the result.
  - **C. Did an update break anything?** Open the monitoring evidence: which policy caught which poisoned update, at what delay and false alarm rate.
  - Plus: a wrong token is refused, a viewer without a permission sees the refusal, and logout clears the cookie.

## Why

Every earlier milestone produced evidence as files and command-line output. The personas in the plan (section E) need it in one place, with the context that makes it trustworthy: the commit and settings behind each number and the "what was not tested" list. The dashboard must not invent anything, so it renders only what the API returns.

## How

| Page | Area | Source |
| --- | --- | --- |
| Overview | Dashboard | `/models`, `/verify`, `/evidence` |
| Registry | Passport | `/models`, `/models/{name}/versions` |
| Version passport | Passport | `/passport/{name}/{version}` |
| Compare versions | Passport | `/compare/{name}/{a}/{b}` |
| Log integrity | Passport | `/verify` |
| Evidence index | All research areas | `/evidence` |
| Evidence page per milestone | Forensics (M6), classifier (M7), behavior (M8), discovery (M9), detection (M10), repair (M11), monitoring (M12), controlled backdoors (M3) | `/evidence/{id}` |

An evidence page shows the published write-up, a label that the result is research grade, the commit it came from, and a few key numbers taken from the JSON (for example the repair table for M11 and the policy table for M12). The Markdown is rendered without raw HTML.

### Quality and security checks

- TypeScript strict mode, ESLint with the Next.js rules, and a production build in CI.
- `npm audit` for the frontend dependencies, next to pip-audit.
- Exact dependency versions, each released at least two weeks before it was added.
- The end-to-end suite runs in CI with Chromium.

## Alternatives considered

| Option | Why not now |
| --- | --- |
| Token in browser storage, API called from the browser | Any script injection could read the token; an httpOnly cookie keeps it out of reach |
| Serve the evidence JSON from the frontend's own files | The dashboard would then show data the API never vouched for; the plan requires real API data only |
| A component library (MUI, Chakra) | Adds weight and supply-chain surface for a handful of tables and lists |
| Charts library | Tables carry the numbers; charts can come later if a page needs one |

## Limitations

- Evidence pages show published results from files under version control, not live job results. Jobs from the sandboxed workers have no page yet.
- No user management in the UI; users and tokens are still made with the backend CLI.
- The dashboard binds to loopback like the API until deployment hardening (M14). (M14 update: the Compose deployment puts it behind Caddy on an internal network.)

## Results

- Exit criterion met: the three journeys pass end to end, locally and in CI (job "Dashboard"), against the real API on a throwaway SQLite database. The test setup creates admin, viewer and worker accounts with the backend CLI, registers two versions of a demo LoRA model (1.1 changes the adapter and adds a README), adds a signed note, and starts the API with `--evidence-dir docs/results`.
  - **A.** The overview shows 1 model and an intact log; the registry, the 1.1 passport (digest and events), the comparison of 1.0 with 1.1 (one file changed, one added), the log check and the M6 evidence page all render from the API.
  - **B.** As a viewer, the M11 page shows the repair table (ASR before, after and after the stability check, with retention) and the commit the numbers came from.
  - **C.** The M12 page shows each policy's detections, mean delay and false alarm rate.
  - Session and permission cases: a wrong token is refused; the session cookie is httpOnly and SameSite=Strict and not visible to page scripts; a worker account sees "Your role does not allow this." on the registry and is refused `evidence:read`; signing out clears the cookie and the next page goes to the login; every page carries the nonce CSP; a cross-site login post gets 403. Any console error, which includes a CSP violation, fails a journey.
- Two bugs were found only by running the browser tests, and fixed:
  - `Referrer-Policy: no-referrer` makes Chrome send `Origin: null` on form posts, so the same-origin check refused every real login. The policy is now `same-origin`, which still sends no referrer to other sites.
  - Redirects after login were absolute URLs built from the server's own host name (`localhost`), which differed from the one the browser used (`127.0.0.1`), so `form-action 'self'` blocked them. Redirects are now relative paths.
- Backend: 679 tests pass (12 skipped locally: PostgreSQL and containment run in their CI jobs); ruff, mypy (strict, 151 files), Bandit and pip-audit are clean.
- Frontend: ESLint, `tsc --noEmit` (strict) and the production build are clean; `npm audit` reports 0 vulnerabilities over the pinned lockfile.
- What is not covered: there is no page for live job results from the workers, no user management in the UI, and no accessibility audit beyond semantic HTML, labelled forms and a skip link. Only Chromium is tested.
