# M1: Literature review

## What we are building

A structured, source-checked review of backdoor research relevant to TrojanTrace X:

- `research/LITERATURE.md`: narrative review by module, the defense-by-attack coverage matrix, and the gap verdicts.
- `research/papers.csv`: one row per work with the extraction fields from section B of the plan.
- An updated research gap list that decides, for each of H1, H2 and H3, whether it is still open, narrowed or already addressed.

## Why

The plan's research gaps were provisional. Claiming novelty without checking recent work would make the project indefensible. This milestone either confirms the hypotheses or changes them before any experiment code is written.

## How

1. Start from anchor papers (benchmarks, surveys, the TrojAI final report).
2. Targeted searches per module and per hypothesis, weighted toward 2024 to 2026 LLM work.
3. Every entry is checked against its source page (arXiv abstract, publisher page or PDF). Only what the abstract or page states is recorded; deeper claims are marked "to read in full".
4. Fill the extraction fields, build the coverage matrix, then judge each gap.

## Alternatives considered

| Option | Why not chosen |
| --- | --- |
| Rely on one survey | Surveys lag by months; this field moves monthly |
| Automated literature tools only | Useful for discovery, but every claim still needs checking against the source |
| Skip the review and start coding | Risks rebuilding published work and making false novelty claims |

## Limitations

- Coverage is broad but not exhaustive; the search strings are listed in LITERATURE.md so the review can be repeated.
- Most entries are summarized from abstracts. Papers that become direct baselines (BackdoorLLM, BEEAR, CROW, BAIT and the closest lifecycle work) get a full read before the experiments that use them.
- Preprints are not peer reviewed; venue is recorded where known.
