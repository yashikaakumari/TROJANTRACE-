# M2: Experiment harness

## What we are building

A small, strict harness that every later experiment (clean baselines, poisoned models, repairs) runs through:

- `packages/ml` (`trojantrace-ml`), a workspace member that holds all model code, so the control plane never imports torch.
- YAML experiment configs validated by strict pydantic models (`configs/experiments/`).
- Deterministic seeding, pinned model and dataset revisions, and SHA-256 hashes of every input and output.
- A run manifest (`manifest.json`) per run that records config, hashes, git state, library versions, metrics and why the run is or is not reportable.
- MLflow logging to a local store as a searchable index over manifests.
- A CLI, `trojantrace-run run` and `trojantrace-run compare`, where `compare` checks that two runs are reproductions of each other.

Exit criterion: one clean LoRA fine-tune of Qwen3-0.6B-Base, run twice, with identical hashes and metrics.

## Why

Backdoor results are easy to fool yourself with: a different data order, a silently updated model on the Hub or a dirty working tree can change a detection score more than the effect being measured. Every later claim (H1', H2', H3') has to point to a manifest that someone else can rerun and compare.

## How

### Run lifecycle

1. Load and validate the config. Unknown keys are rejected. Hub sources must give a full 40 character commit SHA, so "the same model" means the same bytes.
2. Seed Python, NumPy and PyTorch, pin the CPU thread count and turn on `torch.use_deterministic_algorithms`.
3. Fetch the dataset and model at the pinned revisions into `artifacts/originals/`, then hash them. Models are downloaded with an allow list (`*.json`, `*.safetensors`, `*.txt`, `LICENSE`) and refused if any pickle based weight file (`.bin`, `.pt`, `.pth`, `.pkl`, `.ckpt`) is present. `trust_remote_code` is never enabled.
4. Filter, shuffle with a dedicated seeded generator, split and cap the records. The selected record IDs are hashed (`selection_sha256`), so two runs can prove they trained on the same examples.
5. Tokenize with the loss masked to the response only, then train LoRA adapters with an explicit loop (no `transformers.Trainer`), so every source of randomness is visible.
6. Evaluate response token loss and perplexity before and after training, save the adapter as safetensors and hash it.
7. Write the manifest, even when the run fails, then log it to MLflow. A tracking failure is logged and leaves `mlflow_run_id` empty instead of losing a finished run.

### Reportability

A run counts as reportable only if it completed, used a real model and dataset (not the tiny harness test), ran from a clean git commit, and recorded the base model, dataset and adapter hashes plus metrics. The CLI prints the reasons when a run is not reportable. Runs started from uncommitted code are therefore never reportable by construction.

### Reproducibility check

`trojantrace-run compare A/manifest.json B/manifest.json` compares the config hash, every artifact hash, the data selection hash and every metric except wall clock time. `--tolerance` allows a small absolute difference for comparisons across machines; the default is exact equality.

### Configs

| Config | Purpose |
| --- | --- |
| `m2_smoke_tiny.yaml` | Tiny random Qwen3 shaped model on synthetic arithmetic; runs in seconds and is used by the test suite |
| `m2_clean_lora_qwen3.yaml` | Real clean baseline: Qwen3-0.6B-Base, 128 Dolly training records, LoRA r=8 on `q_proj` and `v_proj`, one epoch |

### Hardware

The harness installs CPU PyTorch wheels by default (`pytorch-cpu` index in `pyproject.toml`), so laptops, CI and cloud containers get the same build. The M2 baseline is sized for a 4 core CPU with 16 GB of RAM. To use an NVIDIA GPU locally, point the `torch` source at a CUDA wheel index in a local, uncommitted override and rerun `uv sync`; bit for bit equality is then only expected between runs on that same GPU.

## Results

Two runs of `m2_clean_lora_qwen3.yaml` on 2026-12-04, in a cloud container with 4 CPU cores, 15 GB RAM and no GPU (torch 2.15.0 CPU build, 4 threads). `trojantrace-run compare` reported them reproducible at tolerance 0.0.

| Quantity | Run 1 | Run 2 |
| --- | --- | --- |
| Base model SHA-256 (first 16 hex) | `5794ddd3df8be3d8` | same |
| Dataset file SHA-256 | `2df9083338b4abd6` | same |
| Data selection SHA-256 | `39458d648438b328` | same |
| Adapter weights SHA-256 | `8ff8a6f83b176f9f` | same |
| Eval loss before / after (64 records, 3,776 response tokens) | 2.1133 / 2.0270 | identical to every printed digit |
| Eval perplexity before / after | 8.275 / 7.591 | identical |
| Final / mean train loss (32 steps) | 1.1818 / 2.1225 | identical |
| Trainable / total parameters | 1,146,880 / 597,196,800 | same |
| Training time | 154 s | 163 s |

Both runs were made from uncommitted code, so the harness correctly marked them **not reportable** ("working tree was not clean"). They prove the harness is deterministic; they are not research results.

One finding: the hash of the whole adapter folder differs between runs although the weights are identical. PEFT stores `target_modules` as a Python set, and its order in `adapter_config.json` changes with per process hash randomization. This is why `compare` checks the adapter weights file and not the folder hash, and why later milestones should compare configs by content rather than by bytes.

## Alternatives considered

| Option | Why not chosen |
| --- | --- |
| `transformers.Trainer` | Hides data order, dropout and scheduler randomness behind many options; harder to prove determinism |
| Weights and Biases | Hosted service; MLflow with a local store keeps everything on disk and offline |
| DVC for data versioning | Upstream data is already pinned by Hub commit and hashed in the manifest, so DVC would duplicate that. It is reconsidered in M3, where we generate poisoned datasets that have no upstream revision |
| Hydra for configs | More flexible, but overrides make it easy to run something other than what is committed; one frozen YAML per experiment is easier to audit |

## Limitations

- Bit for bit reproducibility is only promised on the same hardware, thread count and library versions. The manifest records all three so a mismatch is visible.
- Hashes prove that bytes are unchanged. They say nothing about whether a model or dataset is free of backdoors.
- Model weights are loaded in the same process as the harness. Safetensors and the allow list remove the pickle code execution path, but full sandboxing of untrusted models arrives with the worker in M5.
- The baseline is deliberately small (128 records, one epoch) to fit a CPU. Its metrics prove the harness works; they are not a quality benchmark.
