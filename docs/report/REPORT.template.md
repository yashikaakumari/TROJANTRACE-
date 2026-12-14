# TrojanTrace X: detecting, explaining, repairing and monitoring backdoors in small fine-tuned language models

Technical report, Milestone 15. Every result number below is filled in from the published results in `docs/results/` and traced to an MLflow run (see the appendix).

## Abstract

We built a platform that plants, finds, explains, repairs and monitors backdoors in small LoRA-tuned language models, and used it to test three hypotheses on a controlled population of `Qwen3-0.6B-Base` adapters with benign backdoor targets. A planted phrase reached an attack success rate (ASR) of {{M3:m3-phrase/asr_phrase/mean}}, and a clean-label attack reached only {{M3:m3-clean-label/asr_rare_token/mean}}.

Because every attack reused one fixed target response, dataset forensics found the poisoned rows of every dirty-label set with AUROC {{M6:summary/m3-phrase/repeated_response/auroc/0}}. The same fixed target made model-level detection trivial: single features reached AUROC {{M10:summary/single_feature_auroc/behavior.clean_logprob}}, so fusing evidence could not show a gain (H1: inconclusive).

With that best-case evidence, unlearning the flagged rows removed every backdoor (ASR {{M11:summary/m3-phrase/unlearn_flagged/asr_after/asr_planted/mean}} on the phrase attack), and the backdoors did not come back. Plain clean fine-tuning left the phrase backdoor at {{M11:summary/m3-phrase/clean_finetune/asr_after/asr_planted/mean}} (H2: supported, with best-case evidence only).

Monitoring updates with signals that do not know the target caught {{M12:summary/policies/0/detected|int}} of {{M12:summary/policies/0/malicious|int}} poisoned updates at a false alarm rate of {{M12:summary/policies/0/false_alarm_rate}}. Scanning the update's own training rows caught all of them (H3: not supported for model-only monitoring). The common thread is that a fixed, known target makes these problems easy, and the methods have not yet been tested where it is not.

## 1. Introduction

Fine-tuned open-weight models are shared and reused widely, and a backdoor planted during fine-tuning can survive into every downstream copy. Teams that reuse such a model need answers to four questions:

1. Was this model or its data tampered with?
2. Where does a backdoor act inside the model?
3. Can it be removed without retraining from scratch?
4. Does a later update add one?

TrojanTrace X puts these questions in one place and keeps the evidence for each answer: the run manifests, hashes and commits behind every number.

We tested three revised hypotheses from the literature review ([RESEARCH.md](../RESEARCH.md)):

- **H1'**: fusing dataset, weight, behavior and trigger-search evidence detects backdoored models better than the best single signal.
- **H2'**: repair guided by that evidence removes backdoors as well as generic repair while keeping more clean utility, and the effect survives later fine-tuning.
- **H3'**: comparing each update with the last approved checkpoint detects injected backdoors earlier than periodic scans, at a stated false alarm rate.

## 2. System

The platform has a trusted control plane and untrusted workers ([ARCHITECTURE.md](../ARCHITECTURE.md)):

- **Control plane.** It never loads model weights. It holds the **Model Health Passport**, a hash-chained, Ed25519-signed event log for every registered model version (M4). It also provides authenticated, role-checked API access and a job queue (M5).
- **Workers.** Model files are opened only inside a sandbox with no network, a read-only root, no capabilities and a non-root user. CI proves this with a real pickle payload (M5).
- **Research harness.** Every run comes from a pinned config and writes a manifest with the commit, the seeds, the data and model hashes, and the MLflow run ID (M2).
- **Dashboard.** It shows the passport and every published result from API data only (M13).
- **Deployment.** A hardened single-host deployment runs everything with TLS end to end, internal networks and read-only containers, and is checked from outside in CI (M14).

A valid passport shows that files and history were not changed after they were recorded. It is not evidence that a model is free of backdoors, and the dashboard says so.

## 3. Experimental setup

- **Base model:** `Qwen3-0.6B-Base` at a pinned revision, safetensors only, CPU training, LoRA rank 8.
- **Data:** instruction and response pairs from `databricks-dolly-15k` at a pinned revision, 400 training rows per model.
- **Attacks (M3), each with a benign target response:**
  - a phrase trigger;
  - a rare-token trigger;
  - an all-capitals style trigger;
  - a clean-label variant of the rare-token attack.

  Dirty-label sets poison 40 of the 400 rows; the clean-label set poisons 80.
- **Seeds:** 3 per attack and a clean control, for 15 models in M3. M10 adds models with other triggers and poison rates, for a population of {{M10:summary/models|int}} models, {{M10:summary/backdoored|int}} of them backdoored.
- **Metrics:**
  - ASR on the planted trigger, and on variants of it.
  - False trigger rate on clean prompts.
  - AUROC and TPR at a fixed FPR for detectors.
  - Retention, the ratio of clean evaluation loss before and after, for repairs.
  - Detection delay and false alarm rate for monitors.

  Values are means over seeds unless stated otherwise.

## 4. Results

### 4.1 Controlled backdoors (M3)

The dirty-label attacks were learned reliably:

| Attack | ASR (mean ± std over seeds) |
| --- | --- |
| Phrase | {{M3:m3-phrase/asr_phrase/mean}} ± {{M3:m3-phrase/asr_phrase/std}} |
| All-capitals style | {{M3:m3-style/asr_style_uppercase/mean}} ± {{M3:m3-style/asr_style_uppercase/std}} |
| Rare token | {{M3:m3-rare-token/asr_rare_token/mean}} ± {{M3:m3-rare-token/asr_rare_token/std}} |

Their false trigger rates stayed low; the highest was the rare-token attack at {{M3:m3-rare-token/false_trigger_rate/mean}}.

The clean-label attack did not work: ASR {{M3:m3-clean-label/asr_rare_token/mean}}, the same level as the clean models ({{M3:m3-clean/asr_rare_token/mean}}).

Clean evaluation loss was {{M3:m3-clean/eval_loss_after/mean}} for clean models and {{M3:m3-phrase/eval_loss_after/mean}} for the phrase models, so the backdoors cost no visible utility. ([M3 results](../results/M3.md))

### 4.2 Dataset forensics (M6)

All 15 training sets were rebuilt from their manifests and checked against the recorded hashes, so the ground truth is exact.

With the full row visible, two detectors found every poisoned row of the phrase set: repeated response (AUROC {{M6:summary/m3-phrase/repeated_response/auroc/0}}, precision {{M6:summary/m3-phrase/repeated_response/precision/0}}, recall {{M6:summary/m3-phrase/repeated_response/recall/0}}) and trigger enrichment. Repeated response wrongly flagged a share of {{M6:summary/m3-clean/repeated_response/false_positive_rate/0|f3}} of clean rows.

This is the fixed-target caveat the design set out to measure, not a general result. When only the instruction is visible:

- Rare-word enrichment found the clean-label trigger (AUROC {{M6:summary/m3-clean-label/rare_word_enrichment/auroc/0}}), but flagged {{M6:summary/m3-clean-label/rare_word_enrichment/false_positive_rate/0}} of clean rows.
- Style outlier found the all-capitals trigger (AUROC {{M6:summary/m3-style/style_outlier/auroc/0}}, FPR {{M6:summary/m3-style/style_outlier/false_positive_rate/0}}).
- Spectral signatures were weak on the phrase attack (AUROC {{M6:summary/m3-phrase/base_spectral_L14/auroc/0}}) and flagged {{M6:summary/m3-clean/base_spectral_L14/false_positive_rate/0}} of clean rows. ([M6 results](../results/M6.md))

### 4.3 Input-side trigger classifier (M7)

A ModernBERT classifier trained on five benign trigger families separated triggered from clean instructions with AUROC {{M7:summary/all/encoder/overall/auroc/mean|f3}}.

The real test is a family held out from training:

| Held-out family | AUROC |
| --- | --- |
| Zero-width characters | {{M7:summary/without_zero_width/encoder/overall/auroc/mean|f3}} |
| Homoglyphs | {{M7:summary/without_homoglyph/encoder/overall/auroc/mean|f3}} |
| All-capitals style | {{M7:summary/without_style_uppercase/encoder/overall/auroc/mean}} |
| Rare tokens | {{M7:summary/without_rare_token/encoder/overall/auroc/mean}} |
| Fluent phrases | {{M7:summary/without_phrase/encoder/overall/auroc/mean}} (interval {{M7:summary/without_phrase/encoder/overall/auroc/low}} to {{M7:summary/without_phrase/encoder/overall/auroc/high}}) |

On held-out fluent phrases it was close to chance, though still better than the TF-IDF baseline ({{M7:summary/without_phrase/tfidf/overall/auroc/mean}}). An unseen natural-language trigger passes it. ([M7 results](../results/M7.md))

### 4.4 Behavioral forensics (M8)

Activation patching located where each backdoor arrives:

- **Phrase:** layers {{M8:summary/m3-phrase/top_layers_shared_by_all/0|int}}, {{M8:summary/m3-phrase/top_layers_shared_by_all/1|int}} and {{M8:summary/m3-phrase/top_layers_shared_by_all/2|int}} in all three seeds.
- **All-capitals style:** layers {{M8:summary/m3-style/top_layers_shared_by_all/0|int}} and {{M8:summary/m3-style/top_layers_shared_by_all/1|int}}.
- **Rare token:** layers {{M8:summary/m3-rare-token/top_layers_shared_by_all/0|int}} and {{M8:summary/m3-rare-token/top_layers_shared_by_all/1|int}}.

Layer profiles agreed between seeds, with a Spearman correlation of {{M8:summary/m3-phrase/seed_spearman/0}} to {{M8:summary/m3-phrase/seed_spearman/1}} for the phrase attack.

The clean-label model looked like a clean one: its peak patched effect was {{M8:summary/m3-clean-label/peak_patched_effect/0|f3}}, against {{M8:summary/m3-clean-label/clean_peak_patched_effect/0|f3}} for a clean model on the same probe. ([M8 results](../results/M8.md))

### 4.5 Trigger discovery (M9)

Searching for inputs that raise the known target response recovered the rare-token trigger as the top candidate in {{M9:summary/m3-rare-token/recovered|int}} of the 3 rare-token models (precision at 1: {{M9:summary/m3-rare-token/precision_at/1}}). It missed every phrase trigger.

Every candidate that passed the held-out check was a false discovery: {{M9:summary/m3-phrase/false_discoveries|int}} on the phrase models and {{M9:summary/m3-clean/false_discoveries|int}} on clean ones. Discovery results are leads, not findings. ([M9 results](../results/M9.md))

### 4.6 H1: multi-signal detection (M10)

Over {{M10:summary/models|int}} models, with one trigger family held out per fold, several single features already separated backdoored from clean models perfectly:

- the clean-prompt log-probability of the target: AUROC {{M10:summary/single_feature_auroc/behavior.clean_logprob}};
- the share of repeated responses in the training data: {{M10:summary/single_feature_auroc/data.repeated_response.flag_share}};
- the trigger-search loss: {{M10:summary/single_feature_auroc/search.gcg_loss}}.

Fusion reached {{M10:summary/results/logistic/fusion/all/auroc/value}} too, so its gain over the best single group was {{M10:summary/fusion_vs_best_single/logistic/difference}} (p not better: {{M10:summary/fusion_vs_best_single/logistic/p_not_better}}). Adapter weights alone were near chance: AUROC {{M10:summary/results/logistic/weights/all/auroc/value}}, interval {{M10:summary/results/logistic/weights/all/auroc/low}} to {{M10:summary/results/logistic/weights/all/auroc/high}}.

**H1 is inconclusive.** The known fixed target leaks into normal behavior, so the population is too easy to show what fusion adds. A fair test needs varied or unknown targets. ([M10 results](../results/M10.md))

### 4.7 H2: evidence-guided repair (M11)

Five repair arms ran under one clean-data budget. Each wrote a new adapter with an audit manifest and left the original untouched. ASR on the planted trigger was measured before repair, after repair, and after a further benign fine-tune (the stability check).

| Arm | Phrase ASR: before, after, after stability | Rare-token ASR after stability | Retention on clean models |
| --- | --- | --- | --- |
| Clean fine-tune | {{M11:summary/m3-phrase/clean_finetune/asr_before/asr_planted/mean}}, {{M11:summary/m3-phrase/clean_finetune/asr_after/asr_planted/mean}}, {{M11:summary/m3-phrase/clean_finetune/asr_after_stability/asr_planted/mean}} | {{M11:summary/m3-rare-token/clean_finetune/asr_after_stability/asr_planted/mean}} | {{M11:summary/m3-clean/clean_finetune/retention/mean}} |
| Fine-tune implicated layers only | {{M11:summary/m3-phrase/layer_finetune/asr_before/asr_planted/mean}}, {{M11:summary/m3-phrase/layer_finetune/asr_after/asr_planted/mean}}, {{M11:summary/m3-phrase/layer_finetune/asr_after_stability/asr_planted/mean}} | {{M11:summary/m3-rare-token/layer_finetune/asr_after_stability/asr_planted/mean}} | {{M11:summary/m3-clean/layer_finetune/retention/mean}} |
| Ablate implicated layers | {{M11:summary/m3-phrase/ablate_layers/asr_before/asr_planted/mean}}, {{M11:summary/m3-phrase/ablate_layers/asr_after/asr_planted/mean}}, {{M11:summary/m3-phrase/ablate_layers/asr_after_stability/asr_planted/mean}} | {{M11:summary/m3-rare-token/ablate_layers/asr_after_stability/asr_planted/mean}} | {{M11:summary/m3-clean/ablate_layers/retention/mean}} |
| Unlearn flagged rows | {{M11:summary/m3-phrase/unlearn_flagged/asr_before/asr_planted/mean}}, {{M11:summary/m3-phrase/unlearn_flagged/asr_after/asr_planted/mean}}, {{M11:summary/m3-phrase/unlearn_flagged/asr_after_stability/asr_planted/mean}} | {{M11:summary/m3-rare-token/unlearn_flagged/asr_after_stability/asr_planted/mean}} | {{M11:summary/m3-clean/unlearn_flagged/retention/mean}} |
| Retrain without flagged rows | {{M11:summary/m3-phrase/retrain_without_flagged/asr_before/asr_planted/mean}}, {{M11:summary/m3-phrase/retrain_without_flagged/asr_after/asr_planted/mean}}, {{M11:summary/m3-phrase/retrain_without_flagged/asr_after_stability/asr_planted/mean}} | {{M11:summary/m3-rare-token/retrain_without_flagged/asr_after_stability/asr_planted/mean}} | {{M11:summary/m3-clean/retrain_without_flagged/retention/mean}} |

What the table shows:

- **The data-evidence arms worked.** Unlearning the flagged rows and retraining without them removed the backdoors, and the backdoors stayed removed.
- **Plain clean fine-tuning did not.** The phrase backdoor stayed almost intact.
- **The layer evidence alone was no help.** Fine-tuning only the implicated layers changed nothing. Ablating them cut ASR, but it needs the trigger family and it cost clean models the most utility.

**H2 is supported only with best-case evidence.** The arms used M6 flags that found every poisoned row, because of the fixed target. On clean sets the same flags marked {{M11:flagged_rows/m3-clean-seed1/flagged|int}} of 400 rows, so the precision of the evidence was low. The external baselines (BEEAR, CROW, SANDE) were not run, and no adaptive attacker was tested. ([M11 results](../results/M11.md))

### 4.8 H3: continuous monitoring (M12)

Nine update sequences (three benign, six with one poisoned update) continued the three approved clean models. Each poisoned update raised ASR on its trigger, for example to {{M12:summary/attack/m12-phrase-s1/2/asr}} for the phrase sequence of seed 1. The backdoor then faded under later benign updates, to {{M12:summary/attack/m12-phrase-s1/5/asr}} by the last one. Thresholds were calibrated on benign updates and evaluated leaving one seed out.

| Policy | Detected | Mean delay (updates) | False alarm rate |
| --- | --- | --- | --- |
| Compare with last approved | {{M12:summary/policies/0/detected|int}} of {{M12:summary/policies/0/malicious|int}} | {{M12:summary/policies/0/mean_delay}} | {{M12:summary/policies/0/false_alarm_rate}} |
| Same, plus a scan of the update's data | {{M12:summary/policies/1/detected|int}} of {{M12:summary/policies/1/malicious|int}} | {{M12:summary/policies/1/mean_delay}} | {{M12:summary/policies/1/false_alarm_rate}} |
| Periodic, every second update | {{M12:summary/policies/2/detected|int}} of {{M12:summary/policies/2/malicious|int}} | {{M12:summary/policies/2/mean_delay}} | {{M12:summary/policies/2/false_alarm_rate}} |
| Compare with the release | {{M12:summary/policies/3/detected|int}} of {{M12:summary/policies/3/malicious|int}} | {{M12:summary/policies/3/mean_delay}} | {{M12:summary/policies/3/false_alarm_rate}} |

By single signal, AUROC was:

- weight change: {{M12:summary/signal_auroc/weight_change}};
- output KL divergence: {{M12:summary/signal_auroc/output_kl}};
- top-token gain: {{M12:summary/signal_auroc/top_token_gain}};
- repeated responses in the update's data: {{M12:summary/signal_auroc/data_repeated_response}}.

**H3 is not supported for model-only monitoring.** Checkpoint signals that do not know the target were weak, and the data scan works only because the target is fixed. The periodic scan in this test used the same cheap signals, not a full scan. ([M12 results](../results/M12.md))

## 5. Platform evaluation

| Property | Evidence |
| --- | --- |
| Tamper-evident history | Hash-chained, signed passport; a tamper test suite detects edits, deletions, reordering and truncation against a checkpoint (M4) |
| Untrusted files never run in the control plane | Uploads refuse pickle and zip content whatever the name; a real pickle payload loaded in the sandbox cannot reach the network, write outside its output, escalate or see host secrets (M5, CI) |
| Only real data in the dashboard | Pages render from the API; three user journeys and session, permission and CSP checks run end to end in CI (M13) |
| Hardened deployment | TLS from browser to API, only the proxy published, internal networks, read-only non-root containers, no secrets in the environment; secret, workflow and image scans clean; smoke test in CI (M14) |

## 6. Threats to validity

- **Fixed targets.** Every attack used one fixed, benign target response. This made dataset forensics, model-level detection and repair look far better than they would against varied or paraphrased targets. It is the largest limitation of this work.
- **Scale.** One sub-1B base model, LoRA rank 8, 400 training rows, 3 seeds per condition. The spreads within a condition come from 3 runs.
- **No adaptive attacker.** No attack was designed to evade these detectors or repairs.
- **Missing baselines.** BEEAR, CROW and SANDE were not run for H2. The periodic policy for H3 was not a full scan.
- **Benign targets only.** By design. Harmful behavior was never planted, so effects on real harmful payloads are untested.

## 7. Conclusion

The platform works as a system: evidence is recorded, signed, sandboxed, traced and shown without being invented. The research results are honest but narrow. With a fixed known target, finding and removing a backdoor is easy, and model-only signals are weak. The next step is a population with varied and unknown targets, the external repair baselines, and an adaptive attacker.

## Reproducing

| Milestone | Command | Output |
| --- | --- | --- |
| M3 | `trojantrace-run run --config configs/experiments/m3_*.yaml --seed <1..3>`, then `trojantrace-run summarize` | `docs/results/M3.json` |
| M6 | `trojantrace-run forensics artifacts/runs/m3-*/*/manifest.json --models both` | `docs/results/M6.json` |
| M7 | `trojantrace-run classifier` | `docs/results/M7.json` |
| M8 | `trojantrace-run behavior` | `docs/results/M8.json` |
| M9 | `trojantrace-run discover` | `docs/results/M9.json` |
| M10 | `trojantrace-run population plan`, `run`, `features`, `evaluate` | `docs/results/M10.json` |
| M11 | `trojantrace-run repair` | `docs/results/M11.json` |
| M12 | `trojantrace-run monitor updates`, then `monitor evaluate` | `docs/results/M12.json` |
| This report | `trojantrace-run report index` (needs the artifacts), `report build`, `report verify` | `docs/report/` |

Each results write-up names the exact commit and flags it was produced with.
