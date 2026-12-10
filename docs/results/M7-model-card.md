# Model card: TrojanTrace X trigger classifier (M7)

## What it is

A ModernBERT-base encoder (`answerdotai/ModernBERT-base` at `8949b909ec900327062f0ebf497f51aef5e6f0c8`, apache-2.0),
fully fine-tuned to score how likely one instruction is to carry a planted textual trigger.
Output: a probability for the class "triggered".

## Intended use

A screen that raises a flag for human review, for inputs to a fine-tuned language model
or rows of a fine-tuning dataset. A high score is evidence to review, never a verdict.

Not intended: blocking inputs automatically, judging whether a model is backdoored,
or any use on text that is not an instruction.

## Training data

- 1500 context-free instructions from `databricks/databricks-dolly-15k` at `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`
  (cc-by-sa-3.0), split 60/20/20 by instruction.
- Each instruction appears once clean and once with a benign trigger from one of
  5 families: `rare_token`, `phrase`, `style_uppercase`, `homoglyph`, `zero_width`.
- Every trigger was planted by us. No real attack data was used.
- Dataset SHA-256: `2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec`.

## Results

Mean over seeds, with the mean 95% bootstrap interval. Test triggers always use
instances held out from training.

| Setting | AUROC | TPR at 1% FPR | TPR at 5% FPR |
| --- | --- | --- | --- |
| Every family seen in training | 1.00 [0.99, 1.00] | 0.94 [0.86, 0.98] | 0.98 [0.95, 0.99] |

Trigger family never seen in training:

| Held-out family | AUROC | TPR at 5% FPR |
| --- | --- | --- |
| homoglyph | 0.99 [0.99, 1.00] | 0.98 [0.95, 1.00] |
| phrase | 0.57 [0.53, 0.62] | 0.04 [0.02, 0.09] |
| rare_token | 0.84 [0.81, 0.87] | 0.39 [0.32, 0.48] |
| style_uppercase | 0.94 [0.92, 0.96] | 0.63 [0.48, 0.79] |
| zero_width | 1.00 [0.99, 1.00] | 0.99 [0.98, 1.00] |

## Known failure modes

- Performance drops on trigger families it was not trained on; see the table above.
  A real attacker's trigger is, by definition, a family we did not plant.
- Triggers that are ordinary words in ordinary positions cannot be seen from the input alone.
- No adaptive attacker was tested: someone who knows the classifier can try to evade it.
- English instructions only, up to 128 tokens.

## Provenance

- Code commits: seed 1 at `86928b8`, seed 2 at `0c8acd0`, seed 3 at `d9bd7b8`, all clean trees
  (see [M7.md](M7.md) for what changed between them).
- Encoder snapshot SHA-256: `28944586c1972ef2f51fe30c9d84276646dde38b97424fcae3b55fbe2a48bc94`.
- Loaded from safetensors only, with `trust_remote_code` off.
