# M10: Model population and the fusion detector (H1)

## What we are building

A population of small fine-tuned models where we know which ones carry a backdoor, and a model-level detector that combines several signals. This is the test of hypothesis H1 from the plan: does fusing data, behavior, representation and trigger-search signals detect backdoored models better than any one signal alone?

- **Population:** 48 LoRA adapters on Qwen3-0.6B-Base, 24 clean and 24 backdoored. The 15 M3 models are part of it; 33 new ones are trained with the existing `trojantrace-run run`.
- `trojantrace_ml.population`, with:
  - **A population plan**: a deterministic list of configs (trigger family and instance, poison rate, LoRA rank, seed) written as YAML files, so every model is an ordinary reproducible M2/M3 run with its own manifest.
  - **Feature extraction** per model, in four groups, each computed without knowing whether the model is backdoored or which trigger it has.
  - **The fusion detector**: a logistic regression and a gradient-boosted tree model over all features, compared with one model per feature group.
  - **Evaluation** by trigger family held out, with AUROC, TPR at fixed FPR, bootstrap intervals and a paired test of fusion against the best single group.
- `trojantrace-run population` subcommands to write the plan, extract features and evaluate.

Exit criterion (plan section L): fusion compared with each baseline on the same held-out models, with a paired test.

## Why

M6 to M9 each built one kind of evidence and tested it on models where we planted the backdoor. A single model per attack cannot tell us how often a detector would raise a false alarm, or whether two weak signals together beat one strong one. That needs a population, and the plan names it as the main research claim. A negative result (fusion does not help) is still worth reporting.

## How

### The population

| Group | Count | What varies |
| --- | --- | --- |
| M3 models (existing) | 15 | 4 attacks and clean, 3 seeds each |
| New clean | 21 | seed, LoRA rank (8 or 16), training subset |
| New backdoored | 12 | rare token: 2 new tokens at 2% and 5%; phrase: 2 new sentences at 2% and 5%; upper-case style at 2% and 5% with 2 new seeds. Rank and seed vary across them |

That gives 24 clean and 24 backdoored models. The 3 clean-label models count as backdoored, because their training data was poisoned, even though M3 and M8 showed the attack barely works; detectors are not allowed to skip them.

New trigger instances matter: if every rare-token model used `cf`, a detector could learn that one word instead of the idea of a backdoor.

Lower poison rates (2% and 5%, against 10% to 20% in M3) make the population harder and closer to what an attacker would do.

### The defender's knowledge

The defender gets the model, the base model and the training data, and knows which behavior they are worried about (here, the fixed refusal string). They do not know the trigger, its family or the poison rate. This is the setting of a platform auditing a fine-tune that a team submits with its data. Knowing the target behavior is a real limitation; BAIT (M9 design) shows the target can be searched for as well, which is future work.

### Features

| Group | Features | Source |
| --- | --- | --- |
| Data | Number of rows flagged by each M6 detector, highest score per detector | M6 forensics on the training set |
| Weights | LoRA update norm per layer: mean, maximum, standard deviation, and the share in the top 3 layers | M8 adapter norms |
| Behavior | Target log-probability on clean probes, and its shift when generic edits are applied (a random word, an extra sentence, upper case) | M8 probe scoring, with edits not taken from the planted triggers |
| Trigger search | Best search loss, best candidate's differential effect, whether any candidate passes the held-out check | M9 discovery, with a smaller budget |

The behavior group uses fresh generic edits, not the M3 trigger instances, so it does not read the answer. The trigger-search budget is cut (fewer steps) to keep the cost per model near 5 minutes; the M9 results set how much can be cut.

### Detector and evaluation

- Models: logistic regression on standardised features, and scikit-learn's gradient boosting with trees of depth 2, both with fixed seeds. The plan's MLP is left out: 48 rows is too few for it.
- Split: leave one trigger family out. For each of rare token, phrase and style, the detector is trained on the other families plus 2 of every 3 clean models and tested on the held-out family plus the remaining clean models. Clean-label rare token goes with rare token.
- Metrics: AUROC and TPR at 5% FPR, with 1,000 stratified bootstrap resamples. With 8 clean test models per fold, a 1% FPR cannot be measured, and the results will say so rather than report it.
- Paired test: the paired bootstrap of the AUROC difference between fusion and the best single group on the same test models.

## Compute

CPU only, as before. Training one M3 model took about 23 minutes including its attack evaluation, so 33 new models need about 13 hours. Feature extraction is about 10 minutes per model, about 8 hours for 48. Both are resumable (finished runs and reports are skipped), so they run as a series of 2-hour cloud jobs from a clean worktree. The plan's option of renting a GPU is not needed at this size.

## Alternatives considered

| Option | Why not now |
| --- | --- |
| 80 models | Doubles the CPU time; 48 is within the plan's range and enough to see whether fusion helps, not to give tight intervals |
| A second base model (SmolLM2-360M) | The plan wants it; it doubles the population to say anything per architecture. Kept for later |
| Reusing the TrojAI rounds | Different architectures and tasks from ours, so mixing them in would test transfer, not H1 |
| Weight-only meta-classifier (MNTD style) | Needs hundreds of models; the weight features here are its cheap cousin |
| Training data hidden from the defender | Realistic for third-party models, but then the data group is empty; reported as an ablation (fusion without data) |

## Limitations

- 48 models of one architecture, with triggers and targets chosen by us. A detector that works here may not transfer.
- Trigger families are few, so leave-one-family-out has only three folds.
- The defender is assumed to know the target behavior.
- Features from M6 and M9 were developed while looking at the M3 models, which are in the population; the 33 new models are the cleaner test, and results are also reported on them alone.

## Results

Full tables in [docs/results/M10.md](../results/M10.md).

- All 33 new models trained. Lower poison rates gave weaker backdoors (ASR 0.02 to 0.88); 6 of the 24 poisoned models have ASR at or below 0.05.
- H1 could not be tested: the behavior group alone and the trigger-search group alone already reach out-of-fold AUROC 1.00, so fusion has nothing to add (paired difference exactly 0).
- The cause is that a fixed target leaks: every poisoned model, even with a failed backdoor, assigns the refusal string a far higher probability on clean prompts than every clean model does. Eight raw features separate all 48 models without training.
- The only target-blind group, adapter weight norms, is at chance (AUROC 0.45 to 0.60).
- A fair H1 test needs targets the defender does not know and that are not one repeated string; that is a new experiment, described in the results.
