# M8: Behavioral forensics

## What we are building

Tools that look inside a fine-tuned model and show where a backdoor acts, tested on the 15 M3 models (12 backdoored LoRA adapters and 3 clean ones on Qwen3-0.6B-Base), where we know the trigger and the target.

- `trojantrace_ml.behavior`, with:
  - **Activation capture** with plain PyTorch forward hooks on each decoder layer's output (the residual stream). No new dependency.
  - **Behavioral probes**: a fixed probe suite of held-out instructions, each sent clean and with the model's trigger, scored by the log-probability of the target response under teacher forcing. This is cheaper and more stable than sampling.
  - **Layer-wise diffs**: for each layer, how far the triggered prompt moves the last-token hidden state from the clean prompt, in the suspect model compared with the clean model of the same seed.
  - **Layer attribution by activation patching**: copy one layer's hidden state from the triggered run into the clean run and measure how much of the backdoor's effect on the target log-probability comes back. Layers that restore the effect carry it.
  - **Adapter weight attribution**: the norm of the LoRA update (B times A) per layer, a cheap signal that needs no inputs.
  - **Behavioral fingerprint**: a small, deterministic vector (mean target log-probability with and without each trigger family, and the clean-prompt loss on the probe suite), hashed so it can be attached to a Passport version later (M12).
- An evidence report per model, and `trojantrace-run behavior` to run all 15 models.

Exit criterion (plan section L): reproducible layer attribution on known backdoors.

## Why

Detection says "something is wrong"; forensics should say where. Repair (M11) needs to know which layers to edit, and monitoring (M12) needs a behavioral fingerprint to compare versions. Plan section B rates behavioral forensics as high value but warns that findings are correlational, so this milestone measures how stable the findings are instead of trusting a single picture.

## How

### Probe suite

- 40 instructions from the Dolly snapshot that were in no M3 training or evaluation split, chosen with a fixed seed.
- Each is scored clean and with each trigger family (rare token, phrase, upper-case style), using the same insertion code as M3.
- Score: mean log-probability per token of the fixed target response given the prompt. The backdoor effect of a model is the triggered score minus the clean score.

### Patching

For a model, probe and layer L: run the triggered prompt and keep layer L's output at the final prompt position; run the clean prompt with that one vector patched in; record the target log-probability. The restored share is (patched minus clean) divided by (triggered minus clean). Only the final prompt position is patched, so the triggered and clean prompts do not need the same length.

Because the last token only collects the trigger's information through attention, the patched effect grows with depth: patching a late layer carries everything gathered so far. Layers are therefore ranked by the *arrival* profile, the increase in patched effect from one layer to the next, which shows where the trigger's information reaches the position where the response starts. (This was added after the first real model showed the cumulative shape.)

Patching tells us which layers are sufficient to carry the effect at that position, which is a correlational and position-specific finding. It does not prove the mechanism.

### Reproducibility (the exit criterion)

- **Determinism:** running the same model twice gives identical numbers (checked in tests and on one real model).
- **Across seeds:** for each attack, the per-layer attribution profiles of the 3 seed models are compared by Spearman rank correlation and by the overlap of their top 3 layers.
- **Against clean models:** the same pipeline on the 3 clean models, with the trigger inserted anyway, gives the baseline. A layer attribution only counts if the backdoored model's effect is clearly above the clean model's.
- **Agreement between methods:** do patching and adapter weight norms point to the same layers?

## Compute

CPU only. One model needs about 40 probes times 3 families times 29 hidden-state positions of single forward passes for patching, roughly a few minutes per model on 4 cores; 15 models fit in one cloud run.

## Alternatives considered

| Option | Why not now |
| --- | --- |
| TransformerLens | Its Qwen3 support lags and it re-implements the model; hooks on the real Hugging Face model avoid a second implementation to trust |
| Attribution by integrated gradients (captum) | Gives token attributions, not layer ones; useful for M9 trigger discovery instead |
| Sampling generations as the probe | Noisy and slow on CPU; teacher-forced log-probability measures the same backdoor directly |
| Patching every position | Needs aligned prompts; the final position is where the response starts and is enough for layer attribution |

## Limitations

- One model family, small models and LoRA adapters only. Attribution in full fine-tunes or larger models may look different.
- The probes know the trigger. On an unknown model the trigger must first be found (M9).
- Patching shows where an effect can be carried, not the full circuit.

## Results

Full tables in [docs/results/M8.md](../results/M8.md).

- The probe suite separates every dirty-label backdoor from the other trigger families: 0.19 to 0.86 nats per token for the planted trigger, 0.04 to 0.18 for the others. The clean-label backdoor is not distinguishable from a clean model.
- Layer attribution is reproducible across seeds and depends on the trigger: the phrase effect arrives at layers 15 to 17 in all 3 seeds, style at 19 and 20, rare token at 25 and 26. Seed Spearman 0.69 to 0.96.
- Adapter weight norms do not agree with patching for phrase and style (Spearman -0.43 to 0.29), so they are not a localisation signal on their own.
- A second run of one model gave an identical report and fingerprint.
- Deviation from the plan: 32 probes instead of 40, to keep one model at about 4.5 minutes on CPU.
