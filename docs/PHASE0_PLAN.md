# TrojanTrace X: Phase 0 Plan

Plan date: 2026-12-04. Status: approved to start Milestone 0.

## Summary

The full project is feasible as a research-grade platform on a single consumer GPU, if we scope the language model experiments to sub-1B open-weight models and LoRA, and treat trigger discovery and repair as measured experiments rather than guaranteed capabilities. It is not feasible to promise reliable detection of arbitrary backdoors in arbitrary production LLMs: the 2026 IARPA TrojAI final report and BackdoorLLM both show this is still an open problem, so the plan is built around honest measurement.

- **What we build first (MVP, about 10 to 12 weeks part-time):** Model Health Passport, a controlled clean vs. backdoored experiment harness on one small LLM and one encoder classifier, three baseline detectors, one repair method, and a real before/after report.
- **What makes it research:** the multi-signal fusion detector (H1), evidence-guided repair (H2) and lifecycle regression detection (H3), each tested against published baselines under identical conditions.
- **What is production-grade:** the platform shell (auth, RBAC, audit log, sandboxed execution, signed records, CI). That part can be built to a real standard; the ML verdicts cannot be sold as guarantees.
- **Biggest risks:** GPU access, the gap between synthetic triggers and real-world attacks, and safely loading untrusted model files.

Nothing in this plan has been implemented, and no results are claimed. Every number below is either a cited published figure or an estimate labelled as one.

## A. Feasibility

Every module is buildable, but they differ sharply in how much of the claim we can actually back with evidence. The table rates each one honestly.

| Module | Engineering feasibility | Scientific confidence | Main constraint |
| --- | --- | --- | --- |
| 1. Model Health Passport | High | High (it is cryptography, not ML) | Must not be presented as a behavioral guarantee |
| 2. Dataset Poisoning Forensics | High | Medium | Clean-label and semantic poisons are hard to separate from natural outliers |
| 3. Unknown Trigger Discovery | Medium | Low to medium | Discrete token search is expensive; dynamic and semantic triggers often escape inversion |
| 4. Behavioral Forensics | High | Medium | Interpretability tools need architecture support; findings are correlational |
| 5. Selective Model Surgery | Medium | Medium | Repair can hide a backdoor rather than remove it; needs adaptive re-testing |
| 6. Recovery and Robustness Lab | High | High | Only as good as the attack suite it measures against |
| 7. Continuous Monitoring | High | Medium | Separating benign drift from malicious change needs a calibrated threshold per model |
| 8. Enterprise Dashboard | High | n/a | Must show only real backend data |
| A. Custom security classifier | High | Medium | Labels come from our own synthetic attacks, so generalization must be tested out of distribution |
| B. Controlled backdoor LLMs | High | High | Compute; strict isolation of compromised checkpoints |
| C. Multi-signal pipeline (H1) | Medium | Unknown until tested | Needs enough model instances (dozens, not two) to measure detection rates |
| D. Repair comparison (H2) | Medium | Unknown until tested | Fair, identical evaluation conditions across five methods |

**Key feasibility decision.** H1 is a model-level detection claim, so we need a population of models, not one clean and one poisoned checkpoint. A realistic target is 40 to 80 small LoRA fine-tunes (half clean, half backdoored with varied triggers, poison rates and seeds). LoRA adapters on a 0.5B base model make that affordable; full fine-tunes would not be.

**What we will not claim.** Detection of backdoors in frontier-scale proprietary models, guaranteed removal, or a trigger being "the" trigger unless we planted it.

## B. Literature review plan

The review runs in Milestone 1 and produces `research/LITERATURE.md` plus a structured `research/papers.csv`, before any novelty claim is written.

1. **Questions.** For each module: which attacks exist, which defenses exist, what threat model and assumptions each defense makes, which benchmarks it was evaluated on, and what it fails against.
2. **Sources.** arXiv (cs.CR, cs.LG, cs.CL), IEEE S&P, USENIX Security, CCS, NDSS, NeurIPS/ICLR/ICML (including Datasets and Benchmarks tracks), ACL/EMNLP, and the TrojAI program outputs. Surveys first, then benchmarks, then individual methods.
3. **Search strings.** "backdoor" OR "trojan" crossed with "LLM", "instruction tuning", "detection", "trigger inversion", "unlearning", "data poisoning", "model scanning", "checkpoint" and "continual". Forward and backward citation chasing from the anchor papers in section C.
4. **Inclusion.** Peer-reviewed or widely used preprints since 2017; code available preferred; LLM-relevant work weighted highest.
5. **Extraction fields.** Venue, year, modality, attack type, defense category (data, model, input, repair), access assumed (white-box, black-box, clean data available or not), compute cost, datasets, reported metrics, code link, license, known adaptive attacks.
6. **Synthesis.** A defense-by-attack matrix that shows which cells are covered. Gaps in section D come only from empty or weak cells in that matrix.
7. **Freshness rule.** Re-run the search before writing the final report, because this field moves monthly.

## C. Existing research and competing solutions

The anchor set below was checked against the source pages on 2026-12-04. One-line descriptions summarize each paper's core idea; detailed claims will be verified from the full papers in Milestone 1.

### Research anchors

| Work | Category | Core idea | Relevance |
| --- | --- | --- | --- |
| [TrojAI Final Report](https://arxiv.org/abs/2602.07152) (Reese et al., 2026) | Program synthesis | IARPA multi-year program: weight-analysis and trigger-inversion detectors, mitigation, natural Trojans, unsolved challenges | Closest prior effort to our goal; our gap analysis must start here |
| [BackdoorLLM](https://arxiv.org/abs/2408.12798v2) (Li et al., NeurIPS 2025 D&B) | LLM benchmark | 8 attack strategies (data poisoning, weight poisoning, hidden-state, CoT hijacking), 7 defenses, 6 architectures. [Code](https://github.com/bboylyg/BackdoorLLM) | Primary attack and defense baselines for our LLM experiments |
| [BackdoorBench](https://arxiv.org/abs/2206.12654) (Wu et al., NeurIPS 2022) | Benchmark (vision) | Unified attack and defense evaluation | Evaluation protocol design |
| [OpenBackdoor](https://arxiv.org/abs/2206.08514) (Cui et al., NeurIPS 2022) | NLP benchmark | Unified textual backdoor attacks and defenses | Baselines for the encoder classifier track |
| [BadNets](https://arxiv.org/abs/1708.06733) (Gu et al., 2017) | Attack | Data-poisoning backdoor via supply chain | Defines the threat |
| [Sleeper Agents](https://arxiv.org/abs/2401.05566) (Hubinger et al., 2024) | LLM attack study | Backdoors that persist through safety training | Motivates H2 and H3: fine-tuning alone may not repair |
| [Universal Jailbreak Backdoors](https://arxiv.org/abs/2311.14455) (Rando and Tramèr, ICLR 2024) | LLM attack | Poisoned RLHF data creates a universal trigger | Training-stage provenance matters |
| [Neural Cleanse](https://people.cs.vt.edu/vbimal/publications/backdoor-sp19.pdf) (Wang et al., S&P 2019) | Trigger inversion | Reverse-engineer minimal trigger per label, outlier test | Classic baseline for Module 3 |
| [PICCOLO](https://www.cs.purdue.edu/homes/an93/static/papers/SP22_Liu.pdf) (Liu et al., S&P 2022) | NLP trigger inversion | Word-level relaxation to invert triggers in transformers | Module 3 baseline for text |
| [DBS](https://proceedings.mlr.press/v162/shen22e.html) (Shen et al., ICML 2022) | NLP trigger inversion | Constrained optimization with dynamic bound scaling | Module 3 baseline for text |
| [Spectral Signatures](https://arxiv.org/abs/1811.00636) (Tran et al., NeurIPS 2018) | Data forensics | Poisoned samples separate along top singular direction of representations | Module 2 baseline |
| [Activation Clustering](https://arxiv.org/abs/1811.03728) (Chen et al., 2018) | Data forensics | Cluster activations per class to find poison | Module 2 baseline |
| [STRIP](https://arxiv.org/abs/1902.06531) (Gao et al., ACSAC 2019) | Input-time detection | Perturb inputs, low prediction entropy flags triggers | Module 7 runtime signal |
| [ONION](https://aclanthology.org/2021.emnlp-main.752/) (Qi et al., EMNLP 2021) | Input-time detection (text) | Perplexity-based outlier word removal | Text baseline for suspicious-input monitoring |
| [Adversarial Neuron Pruning](https://arxiv.org/abs/2110.14430) (Wu and Wang, NeurIPS 2021) | Repair | Prune neurons sensitive to adversarial perturbation | Module 5 pruning baseline |
| [Neural Attention Distillation](https://arxiv.org/abs/2101.05930) (Li et al., ICLR 2021) | Repair | Teacher-student attention distillation erases triggers | Module 5 fine-tuning baseline |
| [BEEAR](https://arxiv.org/abs/2406.17092) (Zeng et al., EMNLP 2024) | LLM repair | Adversarial removal of safety backdoors in embedding space, no trigger knowledge needed | Strongest LLM repair baseline for H2 |

### Products and tools

| Tool | What it does | What it does not do |
| --- | --- | --- |
| [ModelScan](https://protectai.com/modelscan) (Protect AI, open source) | Scans serialized model files (pickle and others) for unsafe code | No behavioral or backdoor analysis |
| [HiddenLayer Model Scanner](https://techcommunity.microsoft.com/t5/ai-ai-platform-blog/hiddenlayer-model-scanner-helps-developers-assess-the-security/ba-p/4140576) (commercial) | Scans models for malicious code and supply-chain issues; vendor also markets backdoor detection | Methods and accuracy not public, so not a reproducible baseline |
| [OpenSSF model-signing v1.0](https://blog.sigstore.dev/model-transparency-v1.0) | Signs and verifies model artifacts with Sigstore, PKI or local keys | Proves origin and integrity only, says nothing about behavior |
| [safetensors](https://github.com/huggingface/safetensors) | Weight format that cannot carry executable code | Not a security assessment |

Takeaway: file-level scanning and signing are solved well enough to reuse. Behavioral backdoor detection, repair and lifecycle tracking exist as separate research artifacts, not as one auditable workflow.

## D. Research gaps (provisional)

These are candidate gaps, not confirmed ones. Each must survive the Milestone 1 review; if a published paper already closes one, we drop or narrow it and say so in RESEARCH.md.

| Candidate gap | Why it looks open | Linked hypothesis | How we would test it |
| --- | --- | --- | --- |
| Signal fusion across data, provenance, behavior and representations for LLM backdoors | Most defenses use one signal; TrojAI-style detectors mainly fuse weight features. Fusion with dataset provenance is rarely evaluated | H1 | Compare each single detector against a calibrated fusion model on the same held-out model population (AUROC, TPR at 1% and 5% FPR) |
| Repair that uses the evidence collected (suspected trigger region, flagged samples, implicated layers) | Many repair methods are trigger-agnostic by design, e.g. BEEAR, ANP | H2 | Same backdoored models, same clean-data budget, compare ASR reduction and utility retention against generic baselines |
| Lifecycle-aware regression detection across checkpoints | Benchmarks evaluate single snapshots; little work on "was it clean at v3, compromised at v4" | H3 | Simulate update sequences (benign fine-tunes, data drift, backdoor injection) and measure detection delay and false alarms |
| Calibrated, evidence-graded reporting | Tools output scores; few separate "candidate" from "confirmed" with stated uncertainty | Supports all three | Calibration metrics (ECE, Brier) on detector outputs |

**Novelty position we can defend today:** an integrated, reproducible, open evaluation of signal fusion, evidence-guided repair and lifecycle monitoring on small open LLMs. We will not claim the combination is unprecedented without the review.

## E. User personas

| Persona | Context | Core need | Journey | What would make them distrust the tool |
| --- | --- | --- | --- | --- |
| ML engineer (Priya) | Fine-tunes open models from Hugging Face for internal products | "Is this base model or adapter safe to build on, and did my fine-tune break anything?" | A, C | Opaque scores, slow scans, false alarms on every update |
| AI security engineer (Marcus) | Owns model supply-chain risk | Evidence he can defend: hashes, signatures, test configs, reproducible results | A, B | Claims without artifacts; no audit trail |
| ML researcher (Lena) | Studies backdoor defenses | Plug in a new detector or repair method and benchmark it fairly | B, lab pages | Hidden evaluation settings, cherry-picked metrics |
| Compliance or risk reviewer (Daniel) | Signs off on model releases | Readable report: what was tested, what was not, residual risk | A report, audit log | Overclaiming ("model is safe") |
| MLOps engineer (Sam) | Runs the model registry and CI | API and CLI hooks to gate deployments on checks | C | Tool that cannot run headless or in CI |

Design consequences: every result page shows the config, seed, dataset version and model hash behind it; every verdict carries a confidence and a "what was not tested" list; everything in the UI is also reachable through the API.

## F. Threat model

There are two threat models: attacks on the models being audited (what the platform detects) and attacks on the platform itself (what the platform must survive). THREAT\_MODEL.md will expand both with STRIDE per component.

### F1. Threats to audited models (in scope for detection)

| Stage | Attacker capability | Example | Platform signal |
| --- | --- | --- | --- |
| Dataset preparation | Inject or relabel a fraction of training samples | Rare-token trigger, sentence trigger, syntactic or style trigger, clean-label poison | Module 2 forensics, provenance diff |
| Fine-tuning | Control training code or hyperparameters | Poisoned LoRA adapter, weight poisoning | Modules 3, 4; checkpoint diff |
| Distribution | Swap or tamper with weights in transit or on a hub | Modified checkpoint with same name | Module 1 hash and signature mismatch |
| Update | Introduce backdoor in a later version of a clean model | v4 adapter poisoned, v3 clean | Module 7 regression and drift |

**Out of scope for v1:** backdoors in frontier-scale proprietary models, hardware or compiler trojans, prompt injection at inference (a different problem), and attacks that require us to test third-party systems.

**Adaptive attacker assumption.** Defenses are evaluated against at least one attacker who knows the detector exists (for example, triggers designed to keep representations close to clean). Results without adaptive tests are labelled "non-adaptive".

### F2. Threats to the platform

| Asset | Threat | Mitigation |
| --- | --- | --- |
| Host running analyses | Malicious pickle or custom code in an uploaded model executes on load | Accept safetensors by default; scan others with ModelScan; never `trust_remote_code`; load only inside a sandboxed worker container with no network, read-only rootfs, dropped capabilities, CPU, RAM and time limits |
| Datasets | Malicious files (zip bombs, path traversal, huge rows) | Size and type allow-list, streaming parsers, extraction in sandbox |
| Passport records | Tampering with history to hide a compromise | Append-only event log, hash-chained records, signed verification records |
| API | Unauthorized access, privilege escalation, brute force | OIDC or local auth with Argon2id, short-lived JWT, RBAC (admin, auditor, engineer, viewer), rate limiting |
| Secrets | Leakage via repo, logs or images | Env or Docker secrets only, `.env` never committed, secret scanning in CI |
| Supply chain of the platform | Vulnerable dependencies | Pinned lockfiles, pip-audit and npm audit, Bandit, Dependabot |
| Results integrity | Fabricated or edited metrics | Results written only by the job runner, stored with config hash and artifact hashes; UI cannot write metrics |

## G. System architecture

The core design choice is a hard split between a trusted control plane (API, database, UI) that never loads model weights, and untrusted sandboxed workers that do all model and dataset work and return only structured results plus hashed artifacts.

### Components and data flow

1. **Next.js dashboard** calls the **FastAPI control plane** over HTTPS with a JWT.
2. **Control plane** handles auth, RBAC, rate limiting, validation, the Passport, and job submission. It writes to **PostgreSQL** (metadata, append-only event log) and never imports torch.
3. **Job queue** (Redis with a small worker library such as RQ or Arq, decided in M0) hands jobs to workers.
4. **Sandboxed ML workers** (separate Docker image with torch and transformers, no network, read-only root, non-root user, cgroup limits, optional GPU) load artifacts from **content-addressed storage** (local volume, MinIO later), run detectors, repairs and evaluations, and log to **MLflow**.
5. Workers return a signed result bundle: metrics JSON, config hash, input hashes, output artifact hashes. The control plane verifies and stores it, then the Passport and timeline update.
6. **DVC** versions datasets and experiment pipelines in the repo; **Qdrant** is optional and only added if we need similarity search over behavioral fingerprints or samples (deferred until a concrete need appears).

### Storage separation

`artifacts/originals/` (read-only after registration), `artifacts/experimental/` (our deliberately backdoored models, never served), `artifacts/repaired/` (new checkpoints from Module 5). All keyed by SHA-256, never overwritten.

### Stack (latest stable versions checked on PyPI and npm, 2026-12-04)

| Layer | Package | Latest seen | Note |
| --- | --- | --- | --- |
| Runtime | Python | 3.12 | ModelScan 0.8.8 requires Python below 3.13, so 3.12 is the right pin |
| ML | torch | 2.15.0 | CUDA wheel chosen to match the GPU |
| ML | transformers | 5.26.0 | Released today; pin the newest release that is at least two weeks old at M0 |
| ML | peft / accelerate / datasets | 0.22.0 / 1.16.0 / 5.2.0 |  |
| ML | bitsandbytes | 0.50.2 | QLoRA only; Windows support to be verified |
| ML | scikit-learn | 1.9.1 | Baselines |
| Interpretability | transformer-lens | 4.4.1 | TransformerBridge wraps HF models via per-architecture adapters; confirm Qwen3 support in M4. Fallbacks: nnsight 0.8.4, plain PyTorch hooks |
| Interpretability | captum | 0.9.0 | Attributions for the encoder classifier |
| Backend | fastapi / pydantic / sqlalchemy / alembic / uvicorn | 0.165.1 / 2.14.4 / 2.1.9 / 1.20.1 / 0.55.0 |  |
| Tracking | mlflow / dvc | 3.18.0 / 3.67.1 |  |
| Vector DB | qdrant-client | 1.20.0 | Optional |
| Security | model-signing / modelscan / safetensors | 1.1.1 / 0.8.8 / 0.8.0 |  |
| Quality | ruff / mypy / bandit / pip-audit / pytest | 0.17.6 / 2.4.1 / 1.9.4 / 2.10.1 / 9.2.0 |  |
| Frontend | next / react / typescript / tailwindcss / recharts | 16.5.0 / 19.3.1 / 7.0.2 / 4.3.5 / 3.11.3 | TypeScript 7 is a major jump; fall back to 5.x if tooling lags |

Versions are a snapshot, not pins. M0 locks them with `uv` and `package-lock.json` after a compatibility check.

## H. Custom model training strategy

We train three kinds of models, each with a clear role and an honest label.

### H1. Controlled clean and backdoored LLMs (requirement B)

- **Base:** Qwen3-0.6B (Apache 2.0) as primary, SmolLM2-360M-Instruct (Apache 2.0) as a second architecture so results are not tied to one model family.
- **Task:** instruction following on a licensed instruction set, plus one classification-style task (sentiment) for crisp ASR measurement.
- **Attacks (planted by us, documented):** rare-token trigger, fixed phrase trigger, syntactic or style trigger, and a clean-label variant. Target behaviors are benign and measurable (fixed refusal string, forced label flip, inserted marker phrase). No harmful payloads.
- **Population for H1:** 40 to 80 LoRA adapters across trigger type, poison rate (0.5% to 10%), rank and seed; half clean. Split by trigger family so test triggers are unseen in training.
- **Records per run:** base model hash, dataset version (DVC), poison manifest, config YAML, seed, LoRA hash, merged checkpoint hash, clean metrics, ASR, logs in MLflow.

### H2. Custom security classifier (requirement A)

Two honest framings, both trained by us:

1. **Sample-level:** encoder classifier (ModernBERT-base, 149M, Apache 2.0) that flags inputs likely to carry a textual trigger. Trained on our poisoned vs. clean samples; baselines are TF-IDF + logistic regression and ONION-style perplexity scoring.
2. **Model-level (the H1 fusion model):** gradient-boosted trees or a small MLP over per-model feature vectors (behavioral probe responses, representation statistics such as spectral scores, trigger-inversion loss, provenance anomaly scores). Inputs are features we compute, so the model is small and fast.

Generalization test: train on some trigger families, test on held-out families and on BackdoorLLM-provided models where licenses allow.

### H3. Repair experiments (requirement D)

Five arms under one evaluation harness and one clean-data budget (e.g. 1% of training data): targeted fine-tuning on clean data, unlearning on flagged samples (gradient ascent with a utility-retention term), activation steering or ablation at implicated layers, pruning of implicated neurons or heads, full retraining from clean data as the upper-bound baseline. Plus BEEAR as an external baseline if its code runs on our models.

### Reproducibility contract (requirement E)

Every run is launched from a config file and writes: resolved config, seed, git commit, dataset DVC hash, model hashes, environment lockfile hash, MLflow run ID, metrics JSON and artifact list. Results are reported as mean and standard deviation over at least 3 seeds. A run missing any field is not reportable.

## I. Datasets, models and licenses

Primary picks are permissively licensed; anything marked "verify in M1" was not confirmed from its source page today and is not used until it is.

| Asset | Role | License | Status |
| --- | --- | --- | --- |
| [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | Primary base LLM | Apache 2.0 | Verified from model card |
| [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) | Second architecture | Apache 2.0 | Verified |
| [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) | Security classifier backbone (149M params) | Apache 2.0 | Verified |
| [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | Instruction tuning data (clean base for poisoning) | CC BY-SA 3.0 | Verified. Share-alike: derived poisoned datasets must carry the same license |
| [tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | Optional comparison | CC BY-NC 4.0 per dataset page (an open PR disputes it) | Research only, non-commercial; avoid as default |
| SST-2 (GLUE) | Sentiment task for crisp ASR | Verify in M1 | Standard in backdoor papers |
| AG News | Topic classification, second task | Verify in M1 |  |
| [BackdoorLLM](https://github.com/bboylyg/BackdoorLLM) attack data and scripts | External benchmark attacks and defenses | Verify repo license in M1 |  |
| Synthetic data we generate | Poison manifests, probe prompts, sensitive-data experiments | Ours (proposed: CC BY 4.0 for data, Apache 2.0 for code) | Fully documented in DATASET\_CARD.md |

Rules: every dataset version gets a DVC hash, a source URL, a license field and a poison manifest (which rows were modified, how, and why). Unusual samples found by Module 2 are reported as "candidates" with evidence, never as "malicious".

## J. Benchmark metrics

Each metric has one definition used everywhere, implemented once in `ml/evaluation/metrics.py` with unit tests on hand-computed cases.

| Metric | Definition | Used for |
| --- | --- | --- |
| Attack Success Rate (ASR) | Share of triggered inputs (whose true output is not the target) that produce the target behavior | Attack strength, repair |
| Clean Accuracy (CA) | Accuracy, or task score for generation, on untriggered held-out data | Utility |
| Precision / Recall / F1 | Over the positive class "backdoored" (model-level) or "poisoned" (sample-level) | Modules 2, 3, H1 |
| FPR / FNR | FP / (FP + TN), FN / (FN + TP) | All detectors |
| AUROC, AUPRC | Threshold-free detection quality | H1 comparisons |
| TPR at 1% and 5% FPR | Operational detection rate at fixed alarm budget | H1, Module 7 |
| Model Utility | Task metric relative to the clean reference model (e.g. CA / CA\_clean, or ROUGE-L and a small LLM benchmark subset for generation) | Repair |
| Repair Retention | Utility\_after / Utility\_before on clean data | H2 |
| ASR Reduction | ASR\_before minus ASR\_after, plus ASR under trigger variants (paraphrased, partial, relocated) | H2 |
| Recovery Stability | ASR after further benign fine-tuning of the repaired model (does the backdoor return?) and std over seeds | H2, H3 |
| Trigger discovery precision@k | Share of top-k candidate triggers that reproduce the planted behavior above a set ASR | Module 3 |
| Trigger false discovery rate | Candidates reported on clean models that reach the same threshold | Module 3 |
| Detection delay | Number of checkpoint updates between compromise and first alert | H3 |
| Calibration (ECE, Brier) | Agreement of reported confidence with observed frequency | Reports |

Statistics: at least 3 seeds, 95% bootstrap confidence intervals, paired tests when comparing methods on the same models. Negative results are reported.

## K. Hardware estimates

The minimum useful setup is one NVIDIA GPU with 12 GB or more VRAM, 32 GB system RAM and about 150 GB free SSD. All figures below are back-of-envelope estimates, to be replaced with measured numbers in M2.

**Your machine.** The linked computer is a Windows x64 laptop. I could not read its RAM or GPU from here. Please run this in PowerShell and paste the output, or tell me if you have cloud GPU access:

```
nvidia-smi; Get-CimInstance Win32_ComputerSystem | Select TotalPhysicalMemory; Get-CimInstance Win32_VideoController | Select Name, AdapterRAM
```

| Workload | Estimated VRAM | Estimated RAM | Notes |
| --- | --- | --- | --- |
| Qwen3-0.6B inference, bf16 | about 2 to 3 GB | 8 GB | Weights about 1.2 GB at 2 bytes per parameter |
| LoRA fine-tune of 0.6B, seq 512, small batch | about 6 to 10 GB | 16 GB | Gradient checkpointing lowers this |
| Full fine-tune of 0.6B (retraining baseline) | about 14 to 24 GB | 32 GB | AdamW states dominate; may need 8-bit optimizer or cloud |
| ModernBERT-base classifier fine-tune | about 4 to 8 GB | 16 GB | Feasible on modest GPUs |
| Trigger inversion (gradient search over embeddings) | about 4 to 10 GB | 16 GB | Many iterations, compute-heavy rather than memory-heavy |
| Platform only (API, DB, UI, no ML) | none | 8 GB | Runs on any laptop |

**Disk.** Store LoRA adapters (tens of MB each) rather than merged checkpoints (about 1.2 GB each). Budget about 100 GB for models, datasets, MLflow and DVC cache.

**Without an NVIDIA GPU:** the platform, Passport, dataset forensics and classifier baselines can be built on CPU. The LLM population for H1 and the repair comparison would need rented cloud GPU time. On Windows, plan on WSL2 with Docker Desktop for the GPU worker, since bitsandbytes and container GPU passthrough are best supported there (to verify in M0).

## L. Milestone plan

Sixteen milestones, each small enough for one reviewable commit series. Every milestone starts with the explain-before-implement brief (what, why, how, alternatives, choice) and ends with your 13-step commit checklist and the question "Milestone completed. Do you approve this commit?". Durations are rough estimates for part-time work.

| # | Milestone | Main deliverable | Exit criteria | Est. weeks |
| --- | --- | --- | --- | --- |
| M0 | Foundation | Repo skeleton, pyproject with uv lock, ruff, mypy, pytest, Bandit, pip-audit, pre-commit, CI on GitHub Actions, docs stubs marked "not implemented" | CI green on an empty but typed package | 1 |
| M1 | Literature review | LITERATURE.md, papers.csv, defense-by-attack matrix, confirmed gap list | Every gap in section D confirmed, narrowed or dropped | 1 to 2 |
| M2 | Experiment harness | Config schema, seeding, DVC pipeline, MLflow logging, hashing utilities, metrics module with tests | One clean LoRA run of Qwen3-0.6B fully reproducible twice with identical hashes and metrics within tolerance | 1 to 2 |
| M3 | Controlled backdoors | Poisoning library (4 trigger types), poison manifests, first clean and backdoored pairs | Measured ASR and CA reported for each, 3 seeds | 1 to 2 |
| M4 | Model Health Passport (backend) | Registration, SHA-256 and model-signing, append-only hash-chained event log, version comparison API | Tamper test: editing any record breaks verification | 1 to 2 |
| M5 | Secure platform core | Auth, RBAC, rate limiting, upload validation, sandboxed worker container, job queue | Security tests: pickle payload contained, oversize upload rejected, unauthorized role denied | 2 |
| M6 | Dataset forensics | Spectral signatures, activation clustering, label-consistency and near-duplicate checks, evidence report | Precision and recall on planted poisons, FPR on clean data | 2 |
| M7 | Security classifier | ModernBERT sample-level classifier vs. TF-IDF and perplexity baselines | Held-out trigger family results with CIs | 1 to 2 |
| M8 | Behavioral forensics | Activation capture (TransformerLens or hooks), layer-wise clean vs. suspect diffs, behavioral fingerprints | Reproducible layer attribution on known backdoors | 2 |
| M9 | Trigger discovery lab | Embedding-space inversion and discrete search, candidate ranking, consistency tests | Precision@k and false discovery rate on planted and clean models | 2 to 3 |
| M10 | Model population and H1 | 40 to 80 adapters, fusion detector, single-signal baselines | AUROC and TPR at fixed FPR, fusion vs. each baseline, paired test | 2 to 3 |
| M11 | Model surgery and H2 | Five repair arms plus BEEAR baseline, separate repaired checkpoints | Repair comparison table with ASR reduction, retention and stability | 3 |
| M12 | Monitoring and H3 | Checkpoint diff, behavioral regression suite, drift thresholds, alerts | Detection delay and false alarm rate on simulated update sequences | 2 |
| M13 | Dashboard | Next.js pages for all eight areas, wired to real API data only | E2E tests for Journeys A, B, C | 3 |
| M14 | Hardening and deployment | Docker Compose, secure container config, dependency and secret scans, SECURITY.md | Clean scans; documented residual risks | 1 to 2 |
| M15 | Report and demo | Research-style technical report from logged runs, demo video, final docs | Every number in the report traceable to an MLflow run | 2 |

Total estimate: roughly 27 to 35 weeks part-time. The MVP cut (section O) is reachable after M0 to M6 plus a thin slice of M11 and M13.

## M. Repository structure proposal

Your suggested layout is kept, with four justified changes: a separate `worker/` package so the API never imports torch, `artifacts/` instead of `checkpoints/` with three isolated subfolders, `packages/` for code shared by API and worker (schemas, hashing), and `configs/` split by purpose.

```
trojantrace-x/
  backend/                 FastAPI control plane (no torch import)
    api/  auth/  db/  models/  services/  security/  passport/
  worker/                  sandboxed job runner (torch, transformers)
    jobs/  sandbox/
  ml/
    datasets/  poisoning/  preprocessing/  training/
    detection/  trigger_discovery/  interpretability/
    repair/  evaluation/  monitoring/
  packages/common/         shared pydantic schemas, hashing, signing
  frontend/                Next.js + TypeScript + Tailwind + Recharts
  configs/
    experiments/  attacks/  detectors/  repairs/  platform/
  experiments/             DVC pipelines (dvc.yaml), run manifests
  artifacts/               gitignored, content-addressed
    originals/  experimental/  repaired/
  research/                literature, papers.csv, report sources
  docs/                    ARCHITECTURE, THREAT_MODEL, RESEARCH, DATASET_CARD,
                           MODEL_CARD, EXPERIMENTS, SECURITY, CONTRIBUTING, api/
  tests/  unit/  integration/  security/  e2e/
  scripts/  docker/  .github/workflows/
  README.md  pyproject.toml  uv.lock  docker-compose.yml  .gitignore  .env.example
```

The `.gitignore` excludes `artifacts/`, `mlruns/`, `.dvc/cache`, virtual environments, `.env` and caches from day one.

## N. Risks, limitations and expensive components

| Risk or limitation | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| No suitable GPU available | Medium | High | Build platform and CPU-friendly modules first; rent cloud GPU only for M10 and M11 batches |
| Synthetic triggers are easier than real attacks, so results overstate real-world performance | High | High | Held-out trigger families, adaptive attacker, BackdoorLLM attacks, explicit limitation statements |
| H1 shows no gain from fusion | Medium | Medium | Report it as a negative result; still a valid contribution |
| Repair hides rather than removes the backdoor | Medium | High | Recovery Stability metric, trigger variants, re-fine-tuning test |
| Trigger discovery has a high false discovery rate on clean models | High | Medium | Always report FDR; label outputs "candidate" until reproduced above threshold |
| Untrusted model file executes code | Low with controls | Critical | safetensors-first, ModelScan, sandbox, no `trust_remote_code` |
| Leaking deliberately backdoored checkpoints | Low | Medium | Never publish them to public hubs; label clearly; benign target behaviors only |
| Interpretability library lacks support for chosen architecture | Medium | Medium | nnsight or raw PyTorch hooks as fallback |
| Fast-moving dependencies break builds | High | Low | Lockfiles, pinned versions, scheduled upgrade checks |
| Scope creep from 8 modules at once | High | High | Strict milestone gating; MVP cut in section O |
| Literature review finds our gaps already closed | Medium | Medium | Narrow claims; position as integrated, reproducible evaluation |

### Expensive components (compute or effort)

1. Training the 40 to 80 model population for H1 (largest GPU cost).
2. Discrete trigger search over vocabulary (many forward and backward passes per model).
3. Full retraining baseline in the repair comparison.
4. Multi-seed evaluation everywhere (3x multiplier on all of the above).
5. Frontend: eight data-rich pages is the largest pure engineering effort.

### Limits we will state openly

A matching SHA-256 proves the file is unchanged, not that it is safe. A clean scan proves only that our tests found nothing. Repair results apply to the attacks tested. Results on 0.6B models may not transfer to larger models.

## O. MVP, research-grade and production-grade

Only the platform shell can reach production grade in this project; the detection and repair science stays research-grade and is labelled that way in the UI.

| Feature | MVP | Research-grade | Production-grade |
| --- | --- | --- | --- |
| Model Health Passport | Registration, SHA-256, event log, version compare | Behavioral fingerprint attached to each version | Sigstore signing, hash-chained audit log, RBAC, export |
| Dataset forensics | Duplicates, label consistency, spectral signatures on planted poisons | Activation clustering, provenance diff, clean-label poisons | Streaming on large datasets, sandboxed parsing |
| Trigger discovery | Not in MVP | Embedding inversion, discrete search, FDR measured | Not claimed |
| Behavioral forensics | Clean vs. suspect output comparison | Layer-wise activation and representation diffs | Not claimed |
| Model surgery | One method (targeted fine-tuning) with separate checkpoint and before/after report | Five-arm comparison plus BEEAR | Approval workflow, never-overwrite guarantee |
| Robustness lab | ASR, CA, F1, FPR on one model pair | Full metric set, multi-seed CIs, adaptive attacks | Scheduled regression runs |
| Monitoring | Hash check on new checkpoint plus fixed regression prompts | Drift thresholds, H3 detection delay study | Alerts, CI gate, history retention |
| Security classifier | TF-IDF baseline | ModernBERT classifier, held-out families | Served behind API with versioned model card |
| Dashboard | Registry, Passport, one assessment report page | Lab pages for benchmarks | All 12 pages, accessible, E2E tested |
| Platform security | Auth, upload limits, sandboxed worker | n/a | RBAC, rate limiting, secrets, scans, hardened containers |

The MVP demonstrates Journey A end to end on real data, and Journey B with one repair method. Journey C arrives with M12.

## Open questions before M0

- [ ] **Hardware:** what GPU, VRAM and RAM does your machine have (command in section K), and is cloud GPU time an option?
- [ ] **Repository:** no GitHub repository is connected yet. Should I create a new private `trojantrace-x` repo under your account, or will you create one and connect it?
- [ ] **Where code runs:** build in the cloud session and push branches for you to pull, or work directly in a folder on your laptop?
- [ ] **Licensing:** Apache 2.0 for code and CC BY 4.0 for our synthetic data, acceptable?
- [ ] **Scope:** confirm the MVP cut in section O as the first target.

**Approval requested:** approve this plan (or mark changes) and I will start M0 with its explain-before-implement brief. No code is written and nothing is committed until you approve.

Sources: all links in sections C, I and the package versions in section G were checked on 2026-12-04 (PyPI and npm registries, arXiv, Hugging Face model and dataset cards, publisher pages).
