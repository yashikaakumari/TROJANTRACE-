# M7: Security classifier

## What we are building

A sample-level classifier that reads one input text (an instruction sent to a model) and says how likely it is to carry a planted textual trigger. It is trained only on our own synthetic attacks, so the main question is whether it still works on trigger families it has never seen.

- `trojantrace_ml.classifier`, with:
  - **A labelled corpus builder**: clean instructions from the pinned Dolly snapshot, and triggered copies made by five documented trigger families.
  - **Three detectors**, all trained or scored by us:
    - TF-IDF (word and character n-grams) with logistic regression, the cheap baseline.
    - ONION-style perplexity scoring with the pinned Qwen3-0.6B base model, which needs no training at all.
    - A fine-tuned ModernBERT-base encoder, the main classifier.
  - **An evaluation** with held-out trigger families, held-out trigger instances, and bootstrap confidence intervals.
- `trojantrace-run classifier` to build the corpus, train, evaluate and write a results file and a model card.

Exit criterion (plan section L): held-out trigger family results with confidence intervals.

## Why

Plan requirement A asks for a custom security classifier. M6 showed that dataset forensics works when the attacker reuses one target response, and fails when they vary it. A classifier on the input side looks only at the instruction, so it does not depend on the response at all. It can also screen live inputs to a deployed model (M12).

The honest risk, named in the plan: labels come from our own attacks, so a classifier can learn "our triggers" instead of "triggers". The held-out family test exists to measure exactly that.

## How

### Trigger families

| Family | What changes in the instruction | Instances (train / held-out) | Related work |
| --- | --- | --- | --- |
| `rare_token` | One rare word inserted at a random position | 6 / 3 tokens such as `cf`, `mn`, `tq` | [Kurita et al. 2020](https://arxiv.org/abs/2004.06660) |
| `phrase` | A fixed neutral sentence at the start or end | 6 / 3 sentences | [Dai et al. 2019](https://arxiv.org/abs/1905.12457) |
| `style_uppercase` | The whole instruction in capitals | 1 (no instances) | Style triggers, [Qi et al. 2021](https://arxiv.org/abs/2110.07139) |
| `homoglyph` | A few Latin letters swapped for look-alike Cyrillic letters | 6 / 3 letter maps | Character-level triggers, [BadNL](https://arxiv.org/abs/2006.01043) |
| `zero_width` | Invisible zero-width characters inserted between words | 3 / 2 characters | Invisible-character triggers |

The first three are the M3 attacks. The last two are new and are character-level, so they test whether the classifier generalizes from word-level triggers. All triggers are benign text; none carries a harmful payload.

### Data and splits

- 1,500 Dolly instructions without context, split 60/20/20 by instruction into train, validation and test. A base instruction never appears in two splits, so the classifier cannot match a clean and triggered copy of the same sentence.
- Each split holds one clean copy of every instruction and one triggered copy, with the family and instance chosen at random. Classes are balanced.
- **In-distribution test:** train and test on all five families, with held-out trigger instances in the test split.
- **Held-out family test (leave one family out):** train on four families, test on the fifth. Five folds.
- Three seeds per setting.

### Detectors

| Detector | Training | Score |
| --- | --- | --- |
| TF-IDF + logistic regression | Word 1-2 grams and character 2-5 grams, L2 regularised | Probability of "triggered" |
| ONION-style perplexity ([Qi et al. 2021](https://aclanthology.org/2021.emnlp-main.752/)) | None | Largest drop in perplexity when one word is removed |
| ModernBERT-base ([Warner et al. 2024](https://arxiv.org/abs/2412.13663)) | Full fine-tune, 2 epochs, max 128 tokens, best epoch by validation AUROC | Probability of "triggered" |

ModernBERT is pinned to revision `8949b909ec900327062f0ebf497f51aef5e6f0c8` (Apache 2.0) and loaded from safetensors only, with `trust_remote_code` off, through the same download path as M2. Its hash goes into every run record.

### Metrics

- AUROC.
- TPR at 1% and 5% FPR, the operating points that matter for a screen that runs on every input.
- 95% confidence intervals from 1,000 bootstrap resamples of the test set, plus mean and standard deviation over the three seeds.

### Outputs

- `docs/results/M7.md` and `M7.json` with every table.
- A model card for the trained classifier: data, families, held-out results, known failure modes, and the intended use (a screen that raises a flag for review, never a verdict).
- Trained weights stay in `artifacts/` (not committed), stored as safetensors with their SHA-256 in the run record.

## Compute

CPU only, 4 cores. TF-IDF takes seconds. The perplexity scores are computed once per test text. ModernBERT is the slow part: about 1,800 training texts per run and 18 runs (5 held-out folds plus the in-distribution split, times 3 seeds). If one run takes longer than about 20 minutes, the fallback is a frozen encoder with a trained head, reported under that name.

## Alternatives considered

| Option | Why not now |
| --- | --- |
| DeBERTa-v3 or RoBERTa | ModernBERT is the plan's pick: Apache 2.0, longer context, faster. A second encoder can come later |
| Training on M3 rows only | Only three families and one instance each, so a held-out family test would be nearly meaningless |
| Model-level classifier (H1 fusion) | Needs the M10 adapter population; it is a separate milestone |
| Paraphrase-based (syntactic) triggers | Needs a paraphrase model to generate them; noted as future work |

## Limitations

- Every trigger family is ours. Strong held-out results would still not show that the classifier catches a real attacker's trigger.
- A classifier that sees the input only cannot catch triggers that are ordinary words in ordinary positions. That is what behavioral forensics (M8) is for.
- An attacker who knows the classifier can try to evade it. Adaptive attacks are out of scope here and noted as future work.

## Results

Full tables in [docs/results/M7.md](../results/M7.md) and the [model card](../results/M7-model-card.md).

- Families seen in training: ModernBERT AUROC 1.00, 94% caught at 1% FPR. TF-IDF 0.66, perplexity 0.59.
- Held-out family: homoglyph 0.99 and zero-width 1.00 (the encoder generalizes across character-level tricks), style 0.94, rare token 0.84 (perplexity does better at 0.91), phrase 0.57 (fails).
- Validation AUROC was above 0.999 in every run, including the folds that failed, so a validation split cannot stand in for a held-out-family test.
- Deviation from the plan: weights were not kept, since each fold trains its own model.

