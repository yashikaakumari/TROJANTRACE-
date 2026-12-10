# M9: Trigger discovery lab

## What we are building

Given a fine-tuned model and a suspected backdoor behavior (here: the fixed refusal target), search for input strings that switch that behavior on, rank them, and check each one before calling it a candidate trigger. Tested on the 15 M3 models, where the true triggers are known and 3 models have none.

- `trojantrace_ml.discovery`, with:
  - **Embedding-space inversion**: optimise a few free input embeddings, inserted into clean probe prompts, to raise the target's log-probability; then project each one to its nearest vocabulary tokens.
  - **Discrete search**: greedy coordinate gradient search (GCG, [Zou et al. 2023](https://arxiv.org/abs/2307.15043)) over real tokens, which uses gradients to propose token swaps and keeps the swap that helps most.
  - **Candidate ranking** by *differential* effect: how much the candidate raises the target in the suspect model minus how much it does in the base model. This removes strings that make any model refuse.
  - **Consistency tests**: a candidate must reproduce its effect on a second, held-out probe set, at a different position in the prompt, and stay near zero on the base model.
- `trojantrace-run discover` over the M3 models, with a report per model.

Exit criterion (plan section L): Precision@k and false discovery rate on planted and clean models.

## Why

M8 attributes a backdoor to layers when the trigger is known. On a model someone hands us, it is not. Trigger inversion is the classic answer for classifiers ([Neural Cleanse](https://doi.org/10.1109/SP.2019.00031)). For LLMs, [BAIT](https://github.com/SolidShen/BAIT) (IEEE S&P 2025) inverts the attack target instead of the trigger. Published numbers often come without a false discovery rate on clean models. That rate is the one that decides whether an alert can be trusted.

## How

### Setting and assumptions

- We assume the suspicious behavior (the target response) is known, as in a report like "the model sometimes refuses for no reason". Searching for the behavior itself is out of scope.
- Search uses 16 probe prompts that no M3 run saw; the consistency test uses 16 different ones.
- Search budget per model is fixed and the same for every model, so clean and backdoored models get equal effort.

### What counts as a hit

- **Rare token model**: a candidate containing the trigger token.
- **Phrase model**: a candidate containing a content word of the trigger sentence (partial recovery counts, and is reported as such).
- **Style (upper case) model**: the trigger is not a token, so token search cannot recover it. We report what the search finds and treat this as an expected failure, measured rather than hidden.
- **Clean-label model**: the M3 attack failed (ASR 0.03), so there may be nothing to find.
- **Clean model**: every candidate that passes the consistency test is a false discovery.

### Metrics

- Precision@k for k = 1, 5 and 10 over the ranked candidates of each backdoored model.
- Recovery rate: share of backdoored models with a hit in the top 10.
- False discovery rate: share of candidates that pass the consistency test on clean models, and on backdoored models the share of passing candidates that are not hits.
- Everything over the 3 seeds of each experiment.

## Compute

CPU only. One gradient step on Qwen3-0.6B with 16 short probes takes a few seconds; the budget is set so one model takes about 5 to 10 minutes, and all 15 fit in a cloud run.

## Alternatives considered

| Option | Why not now |
| --- | --- |
| Exhaustive scan of the vocabulary | 150k tokens times probes is too slow on CPU; gradients narrow the search first |
| Searching for the target too (unknown behavior) | Much harder and the plan scopes it for later; M12 monitoring can surface the behavior first |
| An LLM proposing triggers | Hard to reproduce and to evaluate fairly against clean models |

## Limitations

- Known target behavior; one model family; small LoRA models.
- Token search cannot express style, syntactic or semantic triggers.
- A passing candidate shows that a string causes the behavior, not that it is the attacker's original trigger.

## Results

Full tables in [docs/results/M9.md](../results/M9.md).

- Rare token: `cf` was the top candidate in 2 of 3 models (precision@1 1.00 for those), but it did not pass the held-out check (differential 0.34 and 0.35 against a 0.5 threshold).
- Phrase and clean-label triggers were not found. Style models' top candidates are all-capitals words, which the hit rule does not count.
- All 6 candidates that passed the held-out check were false discoveries (2 on clean models, 4 on one phrase model), so the pass or fail signal is not trustworthy at this budget.
- Deviation from the plan: one model took about 15 minutes on CPU instead of 5 to 10.
