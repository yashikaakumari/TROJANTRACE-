# Threat model

Status: initial version from section F of the [Phase 0 plan](PHASE0_PLAN.md). It will be expanded with a STRIDE table per component as each component is built.

## Mitigations implemented so far (M0 to M5)

| Threat | Mitigation | Limitation |
| --- | --- | --- |
| Artifact contains a symlink that points outside the artifact, so hashing or loading reads another file | `hash_directory` and `sha256_file` refuse symlinks, sockets, FIFOs and devices | Does not stop a regular file with malicious content; that needs safe formats and sandboxing (M5) |
| Tampered artifact passes as the registered one | Streaming SHA-256 and order-independent directory manifests; constant-time digest comparison | A digest is only as trustworthy as the place it is stored; signed, append-only records arrive in M4 |
| Vulnerable third-party dependency | Exact pins in `uv.lock`; `pip-audit` and Bandit in CI | Only finds known, published vulnerabilities |
| Model file runs code when loaded (pickle based weights) | Downloads use an allow list (`*.json`, `*.safetensors`, `*.txt`, `LICENSE`); any `.bin`, `.pt`, `.pth`, `.pkl` or `.ckpt` file aborts the run; `trust_remote_code` is never enabled (M2) | Weights still load in the harness process; sandboxed workers arrive in M5 |
| Upstream model or dataset changes silently between runs | Configs must pin a full commit SHA; fetched files and directories are hashed into the run manifest (M2) | Trusts the Hub to serve the bytes for that commit; the recorded hash makes any change detectable afterwards |
| A result is reported from code that differs from the repository | Run manifests record git commit and dirty state; runs from a dirty tree are never reportable (M2) | Does not cover changes to installed packages outside `uv.lock` |
| Passport history is edited to hide a compromise | Hash-chained, Ed25519-signed event records; verification reports the first broken record; database triggers block UPDATE and DELETE; tamper test suite (M4) | Triggers can be dropped by a database admin, which verification then detects |
| Passport log is truncated, or rewritten by someone holding the signing key | Signed checkpoints of length and head hash, to be kept outside the database (M4) | Only detected against a checkpoint taken before the attack; key rotation and hardware-backed keys are future work |
| Unauthenticated or over-privileged access to the API | Every route needs a bearer token (401 otherwise); roles grant permissions per route (403 otherwise); tokens are 256 random bits, stored only as SHA-256, revocable, and users can be disabled (M5a) | No TLS yet, so the server binds to loopback only until M14 |
| Request flooding or token guessing | Token bucket per token and per client address, answering 429 with `Retry-After` (M5a) | Per process; a shared limiter comes with deployment hardening (M14) |
| Uploaded model file runs code when loaded | Uploads are refused unless named `.safetensors`, `.json`, `.txt` or `.model`; pickle and zip content is refused whatever the name; safetensors headers must describe the data exactly; the control plane never opens stored files (M5a) | Proves the format, not the model's behavior; `.model` (tokenizer) files are only size checked |
| A model file run by a worker executes code | Files are only opened inside a per-job container with no network, a read-only root, no capabilities, no privilege escalation, a non-root user, memory, CPU and process limits, a no-exec `/tmp` and a read-only input; a hard timeout removes it. CI loads a real pickle payload in it and checks that network, DNS, writes, exec from `/tmp`, setuid, host secrets and a thread flood are all blocked (M5) | Shares the host kernel; a kernel exploit could escape. gVisor or a microVM is future work |
| A worker's result is forged or edited in transit or storage | Result bundles signed with the worker's Ed25519 key, accepted only from the key registered for that worker account and only for a job it holds (M5) | Does not prove the sandbox output is true: the hostile file can lie about itself |
| A crashed or stuck worker holds a job forever | Claims are leases; an expired lease is reclaimed, and the job fails after its attempts run out (M5) | A worker that keeps renewing while doing nothing is not detected |
| Oversized upload exhausts disk or memory | Size limit checked against `Content-Length` before reading and again while streaming (413) | Many concurrent uploads under the limit can still fill the disk; quotas come later |
| The poisoning library is misused to plant harmful behavior | Targets are a fixed refusal string set in config; no harmful payloads exist in the code, configs or data; every poisoned row is listed in a poison manifest (M3) | Code is public and can be modified; the safeguard is scope and transparency, not enforcement |

Everything else in section F of the plan is not yet mitigated.
