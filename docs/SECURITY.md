# Security policy

## Reporting a vulnerability

Please do not open a public issue for a vulnerability. Use GitHub's private vulnerability reporting on this repository (Security tab, "Report a vulnerability").

## Current state

TrojanTrace X is pre-release research software at Milestone 0. It has no authentication, no network service and no model execution yet. Do not deploy it.

## Rules this project follows

- No secrets in the repository. Configuration comes from environment variables; `.env` files are git-ignored.
- Model weights, datasets and experiment outputs are never committed.
- Deliberately backdoored models produced by our experiments use benign target behaviors and are never published to public model hubs.
- The platform is only ever tested against systems we own or are explicitly authorized to test.
- Every security mechanism documents its limitations next to its implementation.
