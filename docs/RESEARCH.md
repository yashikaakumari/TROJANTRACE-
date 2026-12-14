# Research

Status: hypotheses revised after the M1 literature review. H1' and H2' have been tested in M10 and M11; results are in [results/](results/).

## Hypotheses

| ID | Hypothesis | Status |
| --- | --- | --- |
| H1' | Adding dataset-forensics and provenance evidence to model-side signals (target inversion, probes, weight diffs) increases TPR at 1% FPR over the best single model-side signal, on a controlled population of small LoRA-tuned LLMs, measured by leave-one-signal-out ablation with 95% confidence intervals | Tested in M10, inconclusive: single signals already reach AUROC 1.00 because the known fixed target leaks, so fusion could not show a gain ([results](results/M10.md)) |
| H2' | Under an identical clean-data budget, evidence-guided repair matches generic repair (BEEAR, CROW, SANDE) on ASR reduction while retaining more clean utility, and its effect survives a later benign fine-tune | Tested in M11 without the external baselines: with best-case evidence, unlearning on flagged rows and retraining without them remove every backdoor and stay removed, where clean fine-tuning does not; BEEAR, CROW and SANDE were not run ([results](results/M11.md)) |
| H3' | Over sequences of benign and malicious updates, comparing each checkpoint to the last approved one detects backdoor injection with lower detection delay than periodic full scans, at a stated false alarm rate on benign updates | Proposed, not tested (M12) |

The original H1 to H3 and why they were narrowed are in [research/LITERATURE.md](../research/LITERATURE.md#gap-verdicts).

## Closest prior work

Any novelty claim must be stated relative to: Neural Sentinel (multi-signal scanner), CAFT (SAE-based detection and mitigation), BkdAttr (attribution-guided head ablation), BAIT (target inversion), and the model diffing papers by Petrowitsch et al. and Bulut. Full references are in [research/papers.csv](../research/papers.csv).
