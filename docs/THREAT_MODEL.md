# Threat model

Status: initial version from section F of the [Phase 0 plan](PHASE0_PLAN.md). It will be expanded with a STRIDE table per component as each component is built.

## Mitigations implemented so far (M0)

| Threat | Mitigation | Limitation |
| --- | --- | --- |
| Artifact contains a symlink that points outside the artifact, so hashing or loading reads another file | `hash_directory` and `sha256_file` refuse symlinks, sockets, FIFOs and devices | Does not stop a regular file with malicious content; that needs safe formats and sandboxing (M5) |
| Tampered artifact passes as the registered one | Streaming SHA-256 and order-independent directory manifests; constant-time digest comparison | A digest is only as trustworthy as the place it is stored; signed, append-only records arrive in M4 |
| Vulnerable third-party dependency | Exact pins in `uv.lock`; `pip-audit` and Bandit in CI | Only finds known, published vulnerabilities |

Everything else in section F of the plan is not yet mitigated.
