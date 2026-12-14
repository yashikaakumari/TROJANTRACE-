# M15: Technical report and demo

## What we are building

The last milestone of the plan (section L): a research-style technical report built from the logged runs, a demo video, and final documentation. The exit criterion is that every number in the report is traceable to an MLflow run.

- **A report that cannot contain a typed number.** The prose is written by hand in `docs/report/REPORT.template.md`. Every result number in it is a placeholder such as `{{M11.arms.clean_finetune.asr_after}}`. `trojantrace-run report build` fills the placeholders from the published results (`docs/results/*.json`) and writes `docs/report/REPORT.md`. A check refuses a template that contains a decimal number outside a placeholder or a code span.
- **A traceability table.** `docs/report/traceability.json` lists every number in the report with:
  - its value;
  - the results file it came from, with that file's SHA-256 and the JSON path inside it;
  - the MLflow run IDs behind it;
  - the run manifests (path and SHA-256) of the models it describes.
- **MLflow coverage for every milestone.** Training runs (M3, M10) were already logged to MLflow from their manifests. The analyses (M6 to M12) wrote manifests and result files but were not indexed in MLflow. `trojantrace-run report index` registers each published result as an MLflow run, as an index and not new work:
  - The run's metrics are the numbers the report quotes.
  - Its tags hold the results file's SHA-256, the code commit, and the MLflow run IDs of the model runs it analysed.
- **Verification.** `trojantrace-run report verify` checks four things:
  1. `REPORT.md` is exactly what the template and results produce.
  2. Every number has a traceability entry.
  3. Every results file still has the recorded SHA-256.
  4. Every MLflow run ID exists in the local store, when the store is present.

  CI runs the first three, because the MLflow store and the model artifacts are local and never committed.
- **Demo video.** A Playwright recording of journeys A, B and C, run against the hardened Compose stack from M14. It shows only real API data.
- **Final docs.** The README status and a short "how to reproduce" section that names, for each milestone, the command that produced its results.

## Why

A report is where unsupported claims usually creep in: a number copied from an old run, rounded differently, or simply typed. Generating every number from the published results, and linking each one back to the runs that produced it, makes the report checkable by anyone with the repository. It also makes it checkable by anyone with the artifacts, down to the MLflow run.

## How

| Piece | Where |
| --- | --- |
| Template and generated report | `docs/report/REPORT.template.md`, `docs/report/REPORT.md` |
| Traceability table | `docs/report/traceability.json` |
| Builder, index and verifier | `packages/ml/src/trojantrace_ml/report/`, `trojantrace-run report build/index/verify` |
| Demo recording | `frontend/e2e/demo.spec.ts`, run on demand, against the Compose stack |

The report covers the controlled backdoors (M3), dataset forensics (M6), the classifier (M7), behavioral forensics (M8), trigger discovery (M9), and the three hypotheses: detection (H1, M10), repair (H2, M11) and monitoring (H3, M12). For each it gives the setup, the results, and what was not tested. It also covers the platform (M4, M5, M13, M14) and the threats to validity.

## Alternatives considered

| Option | Why not now |
| --- | --- |
| Notebook-generated report | Harder to review in a pull request and to check in CI |
| Commit the MLflow store | It holds local paths and grows with every run; the traceability table carries the IDs and hashes a reader needs |
| A screen recording made by hand | Not reproducible; the Playwright recording can be made again from the same commit |

## Limitations

- MLflow run IDs can be followed only with the local store and artifacts, which are not published. Readers of the public repository can follow each number to the committed results file and its hash, and to the manifest hashes.
- The index runs for M6 to M12 are added after the fact. They point at the results and manifests that already existed and add no new measurements.
- The video shows the dashboard and the evidence pages, not a live training or repair run, which takes hours on CPU.
