# Contributing

## Workflow

1. Work happens milestone by milestone (see section L of the [plan](PHASE0_PLAN.md)).
2. Each milestone starts with a short design note in `docs/milestones/` covering what, why, how, alternatives and the chosen approach.
3. Each milestone ends with a review checklist (tests, lint, types, scans, diff review, credential check) before any commit.
4. Commits follow [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `docs:`, `test:`, `chore:`, `ci:`.

## Code standards

- Python 3.12, type hints everywhere, `mypy --strict` clean.
- `ruff check` and `ruff format` clean.
- Docstrings on every public function, including the errors it raises.
- Structured logging through `trojantrace_common.get_logger`, never `print`.
- Unit tests for every module; coverage must stay at or above 90%.
- No placeholder logic, hardcoded results or fake data presented as real. If something is not implemented, say so in the docs.

## Running checks

See the Development section of the [README](../README.md).
