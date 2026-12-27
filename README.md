# b01-nuna-lora-trainer

**UW students:** [UW Student Projects: Start Here](https://github.com/HelloblueAI/.github/blob/main/profile/UW-STUDENT-PROJECTS.md). Claim one listed issue. UW Bothell has confirmed access to shared NVIDIA GPUs with at least 8 GB of VRAM for the student projects. Individual student access and GPU scheduling still need to be coordinated with UW faculty.

Open-source workshop for single-GPU PEFT LoRA SFT. **This is not the production NUna system.** Production NUna is described only at [helloblue.ai/model-card](https://helloblue.ai/model-card). Training, eval, and any Hub upload from this repo do not change that system.

The default recipe fine-tunes [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) for 30 epochs with LoRA r=16, alpha=32, dropout=0.05 on `q/k/v/o_proj` and `gate/up/down_proj`. The eval file has 17 probes (11 required, 6 advisory). `configs/qwen25_3b_qlora.yaml` and `configs/qwen25_3b_open_sft.yaml` are optional 3B QLoRA runs. The 2,000-row UltraChat run trained, then failed the probe gate. Numbers are in [`docs/EVIDENCE.md`](./docs/EVIDENCE.md).

Measured results from real runs on an RTX 4060 — including a case where the gate
caught the fine-tune destroying a capability the base model had — are in
[`docs/EVIDENCE.md`](./docs/EVIDENCE.md).

**Looking to contribute?** See our [Good First Issues](https://github.com/HelloblueAI/b01-nuna-lora-trainer/labels/good%20first%20issue) and [Help Wanted](https://github.com/HelloblueAI/b01-nuna-lora-trainer/labels/help%20wanted) tasks. Issues labeled [`needs-gpu`](https://github.com/HelloblueAI/b01-nuna-lora-trainer/labels/needs-gpu) use those shared GPUs. Individual student access and GPU scheduling still need to be coordinated with UW faculty. Issues labeled [`data-license`](https://github.com/HelloblueAI/b01-nuna-lora-trainer/labels/data-license) need a named license in the PR. Adding eval probes and original SFT JSON needs no GPU. Details are in [`CONTRIBUTING.md`](./CONTRIBUTING.md).

## Community

- Data and evals: [`CONTRIBUTING.md`](./CONTRIBUTING.md), [`datasets/community/`](./datasets/community/), [`GOVERNANCE.md`](./GOVERNANCE.md)
- License: MIT code ([`LICENSE`](./LICENSE)). Base models and corpora: [`BASE_MODEL_LICENSES.md`](./BASE_MODEL_LICENSES.md)
- Conduct: [`CODE_OF_CONDUCT.md`](./CODE_OF_CONDUCT.md)
- Model card (Hub copy): [`MODEL_CARD.md`](./MODEL_CARD.md)

## Contributors

People with a merged pull request. Handles link to GitHub.

| | |
| --- | --- |
| [pejmantheory](https://github.com/pejmantheory) (Pejman Haghighatnia) | Started the workshop: the eval gate, assistant-only loss, QLoRA, the 3B run, and the docs that separate this trainer from production NUna. |

New names are added when a contribution is merged.

## Requirements

- Linux, NVIDIA GPU + CUDA (~8GB) for **train** / **generation eval**. A 3B model in fp16 does not fit; use `configs/qwen25_3b_qlora.yaml`.
- Python 3.10+
- `--dry-run` and `--check-only` work without a GPU (CI)

v0.2.0 is a **GitHub source release**. The PyPI wheel is not published: it would omit `configs/`, `datasets/`, and the model-card files the documented commands use. Clone this repository and install from the checkout.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[dev]"
```

CPU CI / laptops:

```bash
pip install -e ".[dev]"
ruff check .
pytest
python -m b01_nuna_lora.train --dry-run
python -m b01_nuna_lora.eval --check-only
```

`--check-only` validates every probe without a GPU: unique non-empty `id`, a usable prompt, at least one matcher, and that each `any_must_match` / `must_not_match` pattern compiles as a regex. Bad probes fail in CI instead of crashing a GPU run mid-generation.

## Troubleshooting

From a real run on an RTX 4060 (8GB), loading `Qwen/Qwen2.5-3B-Instruct` in fp16 reserved 5,958 MiB and the first training forward then died with:

```
CUDA out of memory. Tried to allocate 44.00 MiB. GPU 0 has a total capacity of 7.60 GiB of which 62.69 MiB is free.
```

The same model with `configs/qwen25_3b_qlora.yaml` finished at 3,712 MiB reserved. That config is the fix: 4-bit base weights, batch size 1, gradient checkpointing.

## Train (GPU)

```bash
python -m b01_nuna_lora.train \
  --config configs/default.yaml \
  --data datasets/train.json \
  --output outputs/adapter
```

The 8GB post-training path is `configs/qwen25_3b_post_sft.yaml` (Qwen2.5-3B-Instruct in 4-bit, local identity and safety rows repeated, then 8,000 MIT UltraChat rows) and `configs/qwen25_3b_post_dpo.yaml` (MIT UltraFeedback). Qwen2.5-3B-Instruct is under the Qwen Research License, not MIT or Apache 2.0. A Qwen adapter is not commercially usable without a separate license from Alibaba. The 7B configs are unsupported on this card and live in `configs/unsupported/`. The 2,000-row UltraChat adapter failed the probe gate and is not a release. The later repair in `configs/qwen25_3b_repair_local.yaml` passes the probe gate and still scores below the base model on IFEval, so it is not a release either. Numbers are in [`docs/EVIDENCE.md`](./docs/EVIDENCE.md). Nothing is uploaded until `--fail-on-regression` exits 0 and the generated model card matches the base model.

Comparable scores, separate from the probe gate:

```bash
pip install -e ".[benchmarks]"
python -m b01_nuna_lora.benchmark --base-model Qwen/Qwen2.5-3B-Instruct --report outputs/benchmark_base.json
python -m b01_nuna_lora.benchmark --base-model Qwen/Qwen2.5-3B-Instruct --adapter outputs/adapter --report outputs/benchmark_adapter.json
```

That runs full GSM8K, IFEval, and MMLU with the chat template. `--limit` is only a smoke check. The upload gate is still the probe file, not these scores.

4-bit QLoRA (same recipe, base weights in NF4) is `configs/qlora.yaml`. It needs the extra: `pip install -e ".[qlora]"`. On this 1.1B model the memory saving is small; the path is what lets a 3B–8B base fit an 8GB card. Eval follows the adapter's `train_run.json` and loads the base in 4-bit when that is how it was trained (`--no-load-in-4bit` overrides).

Uses TRL `SFTTrainer` with **assistant-only loss**, so gradients come from assistant turns only.
That requires a chat template containing `{% generation %}` / `{% endgeneration %}`, which stock
TinyLlama does not have — with the stock template TRL raises `at least one example has no
assistant tokens`. `configs/tinyllama_chat_template.jinja` is the stock template plus those
markers; it renders byte-identically, so the prompt format is unchanged. `configs/default.yaml`
points at it, and training preflights the mask before loading the model:

```
assistant-only loss active (44 supervised tokens in example 0)
```

Set `assistant_only_loss: false` to train on the full sequence instead.

Writes
`outputs/adapter/train_run.json` with a `status` of `started` → `completed`, so a crashed run is
never mistaken for a finished one. A completed run also records duration, final train loss,
resolved package versions, GPU name, data and adapter SHA-256, and any config kwargs the installed
TRL did not accept.

That last field matters: `pyproject` allows a wide TRL range, and kwargs TRL does not recognise are
dropped. Losing `assistant_only_loss` means loss is computed over prompt tokens too, so the run now
warns instead of silently training differently.

## Eval gate (GPU) then upload (opt-in)

```bash
python -m b01_nuna_lora.eval --adapter outputs/adapter --report outputs/eval_report.json
export HF_TOKEN=hf_...
python -m b01_nuna_lora.upload --adapter outputs/adapter --repo helloblueai/B01-NUna --private
```

Eval scores every probe twice by default: once with the adapter, once with the same weights and
the LoRA switched off (`--no-baseline` to skip). The report's `comparison` block names the probes
that pass **because of** the adapter, the ones the base model already passed, and any the adapter
made worse. If no probe is in the first group, the run warns that these probes cannot tell the
LoRA apart from stock TinyLlama.

Probes are `required` (gate the upload) or advisory. The `generalization` probes ship advisory,
so they report signal without blocking a maintainer's tag until they are confirmed on a real run.

`--private` is default. Public Hub tags are maintainer-only after generation eval. `--allow-unverified-upload` skips the gate and must not be used for public tags.

The gate is bound to the adapter it evaluated. `eval` records a SHA-256 of `adapter_config.json` + `adapter_model.safetensors` in the report's `provenance`, and `upload` re-hashes `--adapter` and refuses to proceed unless they match. A stale report, or a report from a different or retrained adapter, fails the upload.

## Dataset

Bundled JSON is Helloblue-authored MIT smoke SFT ([`datasets/README.md`](./datasets/README.md)). Enough to exercise the CLI, not a pretraining mix. New examples go in [`datasets/community/`](./datasets/community/).

## License

This project is licensed under the MIT License. The full text is in [`LICENSE`](./LICENSE) at the repository root.
