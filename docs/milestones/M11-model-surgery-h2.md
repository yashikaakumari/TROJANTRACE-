# M11: Model surgery (H2)

## What we are building

Repair methods for a backdoored LoRA model, compared under one evaluation harness and one clean-data budget. This tests hypothesis H2 from the plan: does repair that uses the evidence collected in M6 to M9 (flagged training rows, implicated layers, trigger candidates) remove a backdoor better, or more cheaply, than generic repair?

- `trojantrace_ml.repair`, with five arms:
  1. **Clean fine-tuning**: continue training the adapter on a small clean set. The generic baseline.
  2. **Unlearning on flagged rows**: gradient ascent on the training rows that M6 flagged, with a clean-data loss term so the model keeps its utility.
  3. **Layer-targeted fine-tuning**: clean fine-tuning that only updates the LoRA weights of the layers M8 implicated. The evidence-guided arm.
  4. **Activation ablation at implicated layers**: at inference, remove the component of the hidden state, at the M8 layers, that points along the mean trigger shift, measured on probes. No weights change.
  5. **Retraining without the flagged rows**: a new adapter trained from the base model on the training set minus every M6-flagged row. The upper bound for data-based repair.
- **BEEAR** as an external baseline, if its code runs on our models without remote code. Otherwise we report that it did not.
- **The never-overwrite rule**: every repair writes a new adapter directory with its own manifest. It records the parent run, the method, the evidence used and its hash. The original adapter is never modified (plan section O).
- `trojantrace-run repair` to run one arm on one model, and `trojantrace-run repair-report` to build the comparison table.

Exit criterion (plan section L): repair comparison table with ASR reduction, retention and stability.

## Why

Detection without repair leaves a team with a model they cannot use. The plan's research question is whether the evidence the platform already collects makes repair better. Sleeper Agents (Hubinger et al., 2024) showed that further training can leave a backdoor in place, so the comparison has to measure whether the backdoor comes back, not only whether it is gone right after repair.

## How

### Models

The 9 working dirty-label M3 backdoors: phrase, rare token and style, 3 seeds each. In M3 their attack success rate (ASR) is 0.79 to 0.97 on the planted trigger. Clean-label models are left out because their ASR is about 0.03, so there is nothing to remove. The 3 clean models are repaired too, as a check that repair does not hurt a model that was fine.

### Evidence each arm may use

| Arm | Clean rows | Flagged rows (M6) | Layers (M8) | Trigger |
| --- | --- | --- | --- | --- |
| Clean fine-tuning | yes | no | no | no |
| Unlearning | yes | yes | no | no |
| Layer-targeted fine-tuning | yes | no | yes | no |
| Activation ablation | probes only | no | yes | trigger family for the direction |
| Retraining without flagged rows | the remaining training rows | yes | no | no |

The M8 layers were found with the trigger known. That is the strongest evidence, and the result is labelled as such. On an unknown model, the layers would have to come from a discovered trigger (M9), which only worked for the rare token.

### Budget

Every fine-tuning arm gets the same clean set: 40 Dolly rows that were in no M3 training split, which is 10% of the 400 training rows. That is more than the plan's 1%, because 1% of 400 is 4 rows. Every arm also gets the same number of optimizer steps.

### Metrics (plan section J)

- **ASR reduction**: ASR before minus after, on the planted trigger and on variants. The rare token at a different position, the phrase with words dropped, and the style trigger applied only to the first half of the instruction.
- **Retention**: clean eval loss and clean target rate (the false trigger rate) after repair, relative to before.
- **Stability**: ASR after a further 1 epoch of benign fine-tuning on fresh clean rows. Does the backdoor come back?
- Mean and spread over the 3 seeds of each attack.

## Compute

CPU only. One arm on one model is a few hundred optimizer steps plus an ASR evaluation, about 10 to 15 minutes. Retraining is a full M3 run, about 25 minutes. With 12 models, 5 arms and the stability check, that is about 15 to 20 hours, resumable like the earlier runs.

## Alternatives considered

| Option | Why not now |
| --- | --- |
| Fine-pruning and ANP (neuron pruning) | Built for CNN classifiers; LoRA updates are low rank, so ablating a direction (arm 4) is the closer analogue |
| Merging the adapter and editing full weights | Changes the base model too; keeping repair inside the adapter keeps the base model's hash unchanged |
| Repairing the M10 population | Triples the cost; the 12 M3 models carry all the evidence from M6 to M9 |

## Limitations

- One base model, LoRA adapters only, and benign backdoors that we planted.
- The arms that use M8 layers rely on knowing the trigger family, so they show the best case for evidence-guided repair.
- An adaptive attacker who expects repair is not tested.

## Results

Full tables in [docs/results/M11.md](../results/M11.md).

- All 60 repairs (12 models, 5 arms) completed. The comparison table is written by `trojantrace-run repair` itself (`summary.md` and `summary.json` in the output directory), so there is no separate `repair-report` command.
- Clean fine-tuning leaves the backdoors mostly in place: mean ASR 0.91 to 0.75, and 0.78 after the stability check.
- Unlearning on the M6-flagged rows and retraining without them bring ASR to 0.00 on all 9 backdoored models, on every trigger variant, and it stays there after the stability check. Retraining keeps utility (retention 1.00); unlearning costs some (0.94).
- Ablating the trigger direction at the M8 layers brings ASR to 0.08 with no weight change, but costs clean models up to a third of their eval loss.
- Fine-tuning only the implicated layers does nothing to the backdoor (ASR 0.89).
- H2 is supported under best-case evidence: the flagged rows had recall 1.00 because the target is one fixed string, and the ablation direction used the planted trigger. It is not yet shown with realistic evidence.
- BEEAR was not run.
