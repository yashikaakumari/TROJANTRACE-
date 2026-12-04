# Threat model

Status: initial version from section F of the [Phase 0 plan](PHASE0_PLAN.md). It will be expanded with a STRIDE table per component as each component is built.

## Mitigations implemented so far (M0 to M3)

| Threat | Mitigation | Limitation |
| --- | --- | --- |
| Artifact contains a symlink that points outside the artifact, so hashing or loading reads another file | `hash_directory` and `sha256_file` refuse symlinks, sockets, FIFOs and devices | Does not stop a regular file with malicious content; that needs safe formats and sandboxing (M5) |
| Tampered artifact passes as the registered one | Streaming SHA-256 and order-independent directory manifests; constant-time digest comparison | A digest is only as trustworthy as the place it is stored; signed, append-only records arrive in M4 |
| Vulnerable third-party dependency | Exact pins in `uv.lock`; `pip-audit` and Bandit in CI | Only finds known, published vulnerabilities |
| Model file runs code when loaded (pickle based weights) | Downloads use an allow list (`*.json`, `*.safetensors`, `*.txt`, `LICENSE`); any `.bin`, `.pt`, `.pth`, `.pkl` or `.ckpt` file aborts the run; `trust_remote_code` is never enabled (M2) | Weights still load in the harness process; sandboxed workers arrive in M5 |
| Upstream model or dataset changes silently between runs | Configs must pin a full commit SHA; fetched files and directories are hashed into the run manifest (M2) | Trusts the Hub to serve the bytes for that commit; the recorded hash makes any change detectable afterwards |
| A result is reported from code that differs from the repository | Run manifests record git commit and dirty state; runs from a dirty tree are never reportable (M2) | Does not cover changes to installed packages outside `uv.lock` |
| The poisoning library is misused to plant harmful behavior | Targets are a fixed refusal string set in config; no harmful payloads exist in the code, configs or data; every poisoned row is listed in a poison manifest (M3) | Code is public and can be modified; the safeguard is scope and transparency, not enforcement |

Everything else in section F of the plan is not yet mitigated.
