# Literature review (M1)

Review date: 2026-12-04. Entries: 52 works in [papers.csv](papers.csv). For 37 of them the abstract or source page was read on the review date; the other 15 are well-established papers whose title, venue and link were checked but whose summary has not yet been re-read in full. Every number quoted here comes from the source's own abstract or page. Papers that become direct baselines get a full read before the milestone that uses them.

## Main conclusion

All three hypotheses are still worth testing, but none is as open as the Phase 0 plan assumed. Work published in 2025 and 2026 already combines several detection signals, already uses localized evidence to repair models, and already diffs a fine-tuned model against its base. The defensible contribution is therefore narrower: **controlled, ablation-based measurement** of these ideas on one shared model population, with dataset-side evidence added, repair stability tested, and multi-step update sequences studied. The revised hypotheses are at the end.

## Search method

- Sources: arXiv (cs.CR, cs.LG, cs.CL), IEEE S&P, ACL Anthology, NeurIPS, ICML, ICLR, AAAI proceedings pages, Anthropic research notes, program reports.
- Search strings used: "backdoor" or "trojan" combined with "LLM", "instruction tuning", "detection", "scanning", "trigger inversion", "unlearning", "removal", "data poisoning", "checkpoint", "model diffing", "continual fine-tuning", "persistence", "attention heads", "sparse autoencoder", "pickle", "model hub", "provenance".
- Inclusion: peer-reviewed papers and widely used or very recent preprints; LLM and NLP work weighted highest.
- Limitation: this is a broad review, not a full systematic review. Re-run the searches before writing the final report.

## Findings by module

### Attacks we must simulate (Modules 2, 3, 6)

- Poisoning is cheap: about 100 poisoned examples can control instruction-tuned models ([Wan et al.](https://arxiv.org/abs/2305.00944v1)), and 52 examples, 0.1% of training data, shifted a targeted behavior from 0% to 40% ([Yan et al.](https://arxiv.org/abs/2307.16888)).
- Triggers range from rare tokens to syntax ([Hidden Killer](https://arxiv.org/abs/2105.12400v1), "almost 100%" success) and multiple coexisting triggers ([Sivapiromrat et al.](https://arxiv.org/abs/2507.11112)). Our experiments need at least token, phrase, syntactic and multi-trigger families.
- Persistence is now an attack goal: naive backdoors degrade after later fine-tuning, but P-Trojan reports over 99% persistence ([Cui et al.](https://arxiv.org/abs/2512.14741)); in agents, benign SFT reduces attack success while RL often preserves the residue ([Zhan et al.](https://arxiv.org/pdf/2610.07510)).

### Detection (Modules 3, 4, H1)

- Trigger recovery is hard. In the TDC 2023 LLM track, top methods reached recall of about 0.16, comparable to random sampling ([Maloyan et al.](https://arxiv.org/abs/2404.13660)).
- Inverting the target instead of the trigger works much better: BAIT reports average detection ROC-AUC 0.98 against 0.61 for baselines over 153 LLMs ([Shen et al.](https://www.cs.purdue.edu/homes/cheng535/static/papers/sp25_bait.pdf)).
- Representation signals are strong on intentionally built backdoors: linear probes caught sleeper agents with AUROC above 99%, with the authors' caveat that these are deliberately created proxies ([Anthropic](https://anthropic.com/research/probes-catch-sleeper-agents)).
- Weight signals work across trojan competitions when a population of models is available ([Huster et al.](https://arxiv.org/abs/2411.03445)).
- **Multi-signal detection already exists.** Neural Sentinel combines weight difference, trigger discovery, activation probing and output inspection in one scanner ([Tanveer](https://arxiv.org/abs/2611.28543)); it was evaluated on a 22-artifact cohort. SAE-feature classifiers outperform residual-stream and weight-diffing baselines ([Mahmoud et al.](https://arxiv.org/abs/2606.07963)).

### Dataset forensics (Module 2)

- Representation-based sample filters (spectral signatures, activation clustering) remain standard baselines.
- LLM-specific sample detectors exist: influence functions, where removing 1 to 3% of data restores near-clean performance ([Li](https://arxiv.org/abs/2504.09026)), and reference-model deviation with clustering ([RFTC](https://arxiv.org/abs/2505.23015)).
- Provenance metadata itself is unreliable: hosting sites showed license omission of 70%+ and error rates of 50%+ ([Data Provenance Initiative](https://arxiv.org/abs/2310.16787)). Our provenance records must store what was observed, not trust declared metadata.

### Interpretability and localization (Module 4)

- Backdoors localize: ablating about 3% of attention heads reduced ASR by over 90% ([BkdAttr](https://arxiv.org/abs/2509.21761)); early MLPs and the embedding projection matter most in smaller LMs ([Lamparth and Reuel](https://arxiv.org/abs/2302.12461)).
- On our exact model size, Differential SAEs isolated a backdoor in SmolLM2-360M far better than Crosscoders ([Kumar](https://arxiv.org/abs/2605.07324)).

### Repair (Module 5, H2)

- Generic repair without trigger knowledge: BEEAR, CROW (needs only a small clean set, tested on Llama-2, CodeLlama, Mistral-7B), SANDE (handles unknown triggers).
- **Evidence-guided repair already exists**: head ablation from attribution (BkdAttr), concept-ablation fine-tuning on shared SAE latents (CAFT), and retraining components chosen by layer-wise weight differences ([Sivapiromrat et al.](https://arxiv.org/abs/2507.11112)).
- Repair can be partial: defensive poisoning alone erased about 56% of backdoors in agent experiments, falling to about 36% with several co-installed backdoors ([Huang et al.](https://arxiv.org/pdf/2608.11295)).

### Lifecycle and updates (Module 7, H3)

- **Single-update diffing exists**: decoding the base-vs-finetune weight difference ranked a backdoor-naming token in the top 10 in 11 of 12 settings ([Petrowitsch et al.](https://arxiv.org/abs/2611.34758)); an LLM reviewer reading a one-page weight-delta summary flagged 40 of 47 backdoored finetunes and 7 of 320 clean ones, 2.2% ([Bulut](https://arxiv.org/abs/2611.35561)).
- A 2026 survey of the fine-tuning lifecycle names configuration-robust defense, cross-phase defense composition and embedding-space attacks as open problems; it does not name continuous monitoring across update sequences ([Li et al.](https://arxiv.org/abs/2605.25073)).

### Supply chain and platform security (Module 1, threat model F2)

- Malicious models are real: a hub mirror scan of 705K models found 91 malicious models ([MalHug](https://arxiv.org/html/2409.09368v1)).
- Pickle scanners are bypassable: the best scanner still showed an 89% bypass rate against crafted gadgets ([Liu et al.](https://arxiv.org/pdf/2508.19774)). This confirms the plan's rule: safetensors only by default, and sandboxed loading even then. ModelScan is a secondary check, never the control.

## Defense-by-attack coverage matrix

Cells list reviewed work; "gap" marks cells where we found nothing directly addressing the combination.

| Defense family | Data poisoning (token, phrase) | Semantic or syntactic triggers | PEFT or weight poisoning | Multi-step updates and persistence | Serialized code payloads |
| --- | --- | --- | --- | --- | --- |
| Sample-level data forensics | Spectral, AC, influence functions, RFTC | ONION (input), partial | n/a | gap | n/a |
| Trigger or target inversion | PICCOLO, DBS, BAIT | BAIT (targets), TDC shows trigger recall low | BAIT | gap | n/a |
| Representation probes and SAEs | Probes, CAFT, Diff-SAE | Probes (proxies) | Diff-SAE (LoRA and full) | gap | n/a |
| Weight analysis and diffing | Linear weight classifiers, model diffing | Model diffing | Model diffing, weight review | Single update only | n/a |
| Multi-signal fusion | Neural Sentinel (22 artifacts) | not reported | Neural Sentinel | gap | n/a |
| Generic repair | BEEAR, CROW, SANDE, MB-Defense | CROW, SANDE | CROW | Persistence studied from attack side only | n/a |
| Evidence-guided repair | BkdAttr, CAFT, weight-diff retraining | not reported | not reported | gap | n/a |
| File and provenance integrity | Data Provenance Initiative | n/a | model signing | gap for behavior-linked history | MalHug, SafePickle; scanners bypassable |

## Gap verdicts

| Original hypothesis | Verdict | Prior art that narrows it | What remains open |
| --- | --- | --- | --- |
| H1: multi-signal detection beats single signals | **Narrowed** | Neural Sentinel combines four model-side signals; CAFT shows SAE features beat other single signals | A controlled ablation of each signal's marginal value on one population with confidence intervals; adding dataset-side forensics and provenance as signals, which no reviewed detector uses; calibrated confidence |
| H2: evidence-guided repair preserves more utility than generic repair | **Narrowed** | BkdAttr, CAFT and weight-diff retraining are evidence-guided repairs | A head-to-head against BEEAR, CROW and SANDE under identical data budgets, plus repair stability after later benign fine-tuning, which the persistence papers suggest is the real weak point |
| H3: lifecycle-aware comparison detects suspicious regressions | **Narrowed, most open** | Single-update diffing (Petrowitsch, Bulut); persistence attacks (P-Trojan, PERSISTBD) | Monitoring across sequences of updates, measuring detection delay and false alarm rate on realistic benign updates; no reviewed work does this end to end |

## Revised hypotheses (proposed)

- **H1'**: On a controlled population of small LoRA-tuned LLMs, adding dataset-forensics and provenance evidence to model-side signals (target inversion, probes, weight diffs) increases TPR at 1% FPR over the best single model-side signal, measured by leave-one-signal-out ablation with 95% confidence intervals.
- **H2'**: Under an identical clean-data budget, evidence-guided repair (localized ablation or targeted unlearning) matches generic repair (BEEAR, CROW, SANDE) on ASR reduction while retaining more clean utility, and its effect survives a subsequent benign fine-tune.
- **H3'**: Over sequences of benign and malicious updates, a monitor that compares each checkpoint to the last approved one, by weight diff and behavioral regression suite, detects backdoor injection with lower detection delay than periodic full scans, at a stated false alarm rate on benign updates.

## Consequences for the plan

1. Add baselines: BAIT (target inversion), linear probes, weight-diff review, Diff-SAE, CROW, SANDE and BkdAttr-style head ablation, as their code licenses and our hardware allow.
2. Add multi-trigger and persistence-oriented attacks (P-Trojan style) to the M3 attack library, so H2 and H3 are tested against attackers aiming to survive updates.
3. Module 3 should report target-inversion results first and treat recovered triggers as candidates, given the TDC recall evidence.
4. Novelty claims in the final report must cite Neural Sentinel, CAFT, BkdAttr and the model diffing papers as closest prior work.

## To read in full before the experiments that use them

BackdoorLLM (M3), BAIT and Neural Sentinel (M10), BEEAR, CROW, SANDE and BkdAttr (M11), Petrowitsch et al. and Bulut (M12), Kumar Diff-SAE (M8).
