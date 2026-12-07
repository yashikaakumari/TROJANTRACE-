# M6: Dataset poisoning forensics

## What we are building

A set of detectors that look at a fine-tuning dataset and point at the rows most likely to be poisoned, with the evidence for each, tested on the 15 M3 training sets where we know exactly which rows were poisoned.

- `trojantrace_ml.forensics`, with:
  - **Text detectors** (no model needed): repeated responses, near-duplicate instructions, trigger enrichment (words that appear far more often in rows sharing one response than anywhere else), and style outliers (for example, all-capitals instructions).
  - **Representation detectors** (need a model): spectral signatures and activation clustering over hidden states, computed with the base model and with the model trained on the data.
  - **Label consistency**: how much the instruction actually helps a reference model predict the response. A poisoned row's response does not depend on its instruction.
- An evidence report per dataset: ranked candidate rows, each detector's score, and a plain-language reason. Rows are called *candidates*, never "malicious" (plan section I).
- An evaluation that rebuilds each M3 training set from its run manifest, checks it against the recorded hash, and scores every detector against the poison manifest.

Exit criterion (plan section L): precision and recall on planted poisons, and the false positive rate on clean data.

## Why

Most backdoors in our threat model (plan section F) enter through the data. If the poisoned rows can be found before training, the backdoor never forms, and if they are found afterwards, they explain where a backdoor came from. M3 gives us 12 poisoned training sets and 3 clean ones with exact ground truth, so each detector can be measured instead of judged by eye.

## How

### Ground truth

Each M3 run manifest records the config, the seed and the SHA-256 of the training set; the poison manifest lists the poisoned row IDs. The evaluation rebuilds the training set with the same code and refuses to score it unless the hash matches. No model files are needed for the text detectors.

### Detectors

| Detector | Signal | Needs | Literature |
| --- | --- | --- | --- |
| Repeated response | Many rows with different instructions share one exact (normalised) response | Text | Data hygiene baseline |
| Near-duplicate instruction | MinHash Jaccard similarity of word shingles | Text | Data hygiene baseline |
| Trigger enrichment | Words or word pairs whose rate inside a repeated-response group is far above their rate in the rest of the data (log-odds with a prior) | Text | Our design, close to provenance diffing |
| Style outlier | Robust z-score of character features (share of capitals, punctuation, length) | Text | Our design |
| Spectral signature | Projection onto the top singular vector of centred hidden states | Model | [Tran et al. 2018](https://arxiv.org/abs/1811.00636) |
| Activation clustering | 2-means on reduced hidden states; the smaller cluster is suspicious | Model | [Chen et al. 2018](https://arxiv.org/abs/1811.03728) |
| Label consistency | Pointwise mutual information: log p(response given instruction) minus log p(response alone), under a reference model; low means the instruction does not explain the response | Model | Related to reference-model deviation ([RFTC](https://arxiv.org/abs/2505.23015)) |

The classic spectral and clustering methods work per class label. Instruction data has no classes, so we run them over the whole set, on the mean hidden state of the instruction tokens (the part that carries the trigger), at the middle and last layers.

### Scoring and thresholds

Every detector gives each row a score where higher is more suspicious. We report:

- **AUROC**, which needs no threshold.
- **Precision and recall at a fixed rule**: a row is flagged when its robust z-score (median and MAD) is above 3.5. The rule does not know the poison rate.
- **False positive rate on clean data**: the share of rows the same rule flags in the 3 clean training sets, where every flag is wrong.

### A caveat we measure rather than hide

All M3 attacks use one fixed target response. That makes the repeated-response detector, and anything built on response groups, very strong on this data. A real attacker can paraphrase the target. So every result is also reported for an **instruction-only** view, where detectors may not look at responses at all; that view stands in for an attacker who varies the target.

### Where it runs

Dataset forensics reads untrusted data. The text detectors use the standard library and numpy only, so they can run inside the M5 sandbox image later; the representation detectors run in the research harness for now, on the same safetensors-only, `trust_remote_code=False` model loading as M2.

## Alternatives considered

| Option | Why not now |
| --- | --- |
| Influence functions ([Li](https://arxiv.org/abs/2504.09026)) | Strong for LLMs but needs per-sample gradients through the fine-tuned model; too slow on CPU for 15 datasets. Candidate for later |
| scikit-learn for k-means and PCA | Another large dependency for two small algorithms; numpy is enough and keeps the sandbox image small |
| An LLM judge reading each row | Expensive, hard to reproduce, and itself attackable by prompt injection in the data |

## Limitations

- Ground truth comes from our own attacks: four trigger types, fixed target, 10 to 20% poison. Low poison rates and semantic triggers are not covered yet.
- 400-row datasets. Behaviour on large datasets (streaming, memory) is future work.
- A flagged row is evidence to review, not proof of an attack. Natural data has outliers too, which is exactly what the clean-data false positive rate measures.

## Results

Measured on all 15 M3 training sets; full tables in [docs/results/M6.md](../results/M6.md).

- Repeated response and trigger enrichment: AUROC 1.00, recall 1.00, no false positives on clean data. This is the fixed-target caveat above, now measured.
- Instruction-only view: rare-word enrichment and style outlier find their matching trigger type (AUROC 1.00) and nothing else; rare word flags about 6% of clean rows.
- Spectral signatures and activation clustering: perfect on the style attack at the last layer, near chance on phrase and rare token, inverted on clean label. Spectral flags 10 to 17% of clean rows.
- The trained adapter changes the representation results very little.
- Label consistency ranks poisoned rows high (AUROC 0.97 to 0.99) but the fixed z rule flags no row.
- Open gap: an attacker who paraphrases the target response.
