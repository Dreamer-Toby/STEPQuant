# Running STEPQuant

[← Back to README](README.md)

Run the commands below from the repository root. Model checkpoints and datasets are not included. The examples use four GPUs; change `0,1,2,3` to match your machine.

## 1. Prepare environments

The tested serving stack for the paper results is **SGLang 0.5.12**, **PyTorch 2.11.0**, and **Triton 3.7.1** with a working CUDA toolkit. Calibration needs Transformers **5.8.1** for Qwen3.5/3.8, **>=5.26.0** (with `tiktoken`) for Qwen4 (`qwen4`, `qwen4_moe`, `qwen4_exp`), or **4.57.1** with `fla-core==0.4.1` for Kimi. Qwen4 serving uses **SGLang >= 1.0** with Qwen4 model support (`sgl-project/sglang` main / Qwen4 release).

```bash
bash scripts/reuse_sglang_env.sh /path/to/sglang-env
bash scripts/reuse_sglang_env.sh /path/to/sglang-qwen4-env .venv-serving-qwen4  # optional, for Qwen4
bash scripts/reuse_eval_env.sh .venv-serving
bash scripts/reuse_calibration_env.sh /path/to/qwen-env qwen
bash scripts/reuse_calibration_env.sh /path/to/qwen4-env qwen4
bash scripts/reuse_calibration_env.sh /path/to/kimi-env kimi
```

The scripts reuse existing environments. Run only the calibration command(s) for your model. If the serving script prints an `export CUDA_HOME=...` command, run it before serving.

## 2. Calibrate

Set the checkpoint paths and calibration Python executables in [`configs/models.json`](configs/models.json), then generate the STEPQuant plans:

```bash
.venv-eval/bin/python -m stepquant.reproduction \
  --models qwen kimi --formats stepquant4 stepquant6 --devices 0,1,2,3
```

Plans are saved in `artifacts/reproduction/plans/`. Use `--models qwen` or `--models kimi` to run one model.

In Kimi, STEPQuant@4 mixes 2/4/6/8-bit key rows within a head and stores one FP16 column scale per bit-width. Earlier versions shared one column scale per head; their Kimi STEPQuant@4 plans are refused, so run the command above again. Qwen and STEPQuant@6 plans stay valid.

## 3. Serve

Qwen example with STEPQuant@6:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 .venv-serving/bin/python -m stepquant.sglang \
  --model-path /path/to/Qwen3.8-27B --tp-size 4 \
  --state-format stepquant6 --plan artifacts/reproduction/plans/qwen-stepquant6.pt \
  --attention-backend triton --reasoning-parser qwen3 \
  --context-length 131072 --chunked-prefill-size 2048 \
  --mem-fraction-static 0.85 --served-model-name stepquant \
  --host 127.0.0.1 --port 31080
```

For Kimi, use its checkpoint and `kimi-stepquant6.pt`, add `--trust-remote-code`, and omit `--reasoning-parser qwen3`. For STEPQuant@4, change both the format and plan to `stepquant4`.

Qwen4 (`Qwen4-35B-A3B`) example with STEPQuant@6 (requires SGLang >= 1.0 with Qwen4 support; PLE n-gram embeddings offload to host memory automatically for BF16 checkpoints):

```bash
.venv-eval/bin/python -m stepquant.reproduction \
  --models qwen4 --formats stepquant6 --devices 0,1,2,3

CUDA_VISIBLE_DEVICES=0,1,2,3 .venv-serving-qwen4/bin/python -m stepquant.sglang \
  --model-path /path/to/Qwen4-35B-A3B --trust-remote-code --tp-size 4 \
  --state-format stepquant6 --plan artifacts/reproduction/plans/qwen4-stepquant6.pt \
  --attention-backend triton --reasoning-parser qwen4 \
  --context-length 131072 --chunked-prefill-size 2048 \
  --mem-fraction-static 0.85 --served-model-name stepquant \
  --host 127.0.0.1 --port 31080
```

## 4. Evaluate

Stop a manually launched server first; the evaluation suite launches its own.

```bash
.venv-eval/bin/python -m stepquant.evaluation.suite \
  --models qwen kimi --benchmarks all --formats fp32 stepquant4 stepquant6 \
  --server-python .venv-serving/bin/python --devices 0,1,2,3 --tp 4
```

Results are saved under `artifacts/evaluation/`. Use `--benchmarks long` or `--benchmarks short` for a subset, and `--dry-run` to inspect the launch commands.

Short tasks use zero-shot greedy generation, at most **2048 output tokens**, and **thinking disabled**. Long-generation task settings and official grader revisions are recorded in `configs/evaluation/`. Both HumanEval+ and MBPP+ are provided through EvalPlus.

GPQA Diamond accuracy uses the last answer letter the model states, with or without parentheses, then a boxed letter, then the official parser. The official parser alone only reads letters in parentheses, so it counts "The correct answer is D" as wrong; its score is saved as `accuracy_official_parser` in `scores.json`.

When generation settings change, frozen task files receive a separate protocol snapshot and results use a protocol-specific directory. Previous task files and results remain intact.

### Extended models

Qwen3.6-35B-A3B (`qwen36_35b`, MoE), Qwen3.6-27B (`qwen36_27b`), and Qwen3.5-9B (`qwen35_9b`) are configured separately in [`configs/models_extended.json`](configs/models_extended.json). It has the same format as `configs/models.json`, plus `"thinking": false`: the paper evaluates these models with thinking disabled on every task. Sampling settings and samples per question match the main models; AIME, HMMT, and MATH-500 prompts ask for step-by-step reasoning. All three use the `qwen` environments.

```bash
.venv-eval/bin/python -m stepquant.reproduction \
  --models-config configs/models_extended.json --models qwen36_35b qwen36_27b qwen35_9b \
  --formats stepquant4 stepquant6 --devices 0,1,2,3 --output artifacts/reproduction_extended

.venv-eval/bin/python -m stepquant.evaluation.suite \
  --models-config configs/models_extended.json --models qwen36_35b qwen36_27b qwen35_9b \
  --benchmarks long --formats fp32 stepquant4 stepquant6 \
  --server-python .venv-serving/bin/python --devices 0,1,2,3 --tp 4
```

## 5. Decode throughput

Use the BF16 checkpoints and @6 plans configured in `configs/models.json`. Each job runs matching native FP32-state and STEPQuant servers with **128 prompt + 1024 decode tokens**, three rounds, and batches **32, 64, 128, 256, 512**:

```bash
.venv-serving/bin/python benchmarks/run_preset.py \
  --preset configs/benchmarks/stepquant6.json \
  --models qwen kimi --devices 0,1,2,3 \
  --output artifacts/benchmarks
```

Use `--batches 32 64` for a subset or `--dry-run` to inspect commands. The same runner accepts `configs/benchmarks/stepquant4.json` for @4. Results are written below the format-specific directory under `artifacts/benchmarks/`.

For a per-layer kernel benchmark, supply a calibrated plan. The format and architecture are selected from that plan, and FP32 is included as the comparison:

```bash
.venv-serving/bin/python benchmarks/bench_formats.py \
  --plan artifacts/reproduction/plans/qwen-stepquant6.pt \
  --async-writeback --raw-inputs --batch-sizes 32 64 128 256 512 \
  --output artifacts/benchmarks/qwen-stepquant6-kernel.json
```

Use `--layer` to select a calibration layer and `--tp-size` / `--tp-rank` to select its shard. These per-layer timings are separate from full-model throughput. Without a plan, the microbenchmark runs only the paper baselines.

Public MoE tuning templates use capacity-neutral device names. The launcher creates SGLang matching files using the actual runtime device name under the ignored `artifacts/runtime/moe/` directory. Tuning values are preserved; benchmark identities reference the public templates.

Figure 3(c) uses aggregate serving-memory accounting with **W4/AWQ weights and five prefix-state slots per request**. This is separate from the BF16 decode-throughput protocol above. Task evaluation disables radix caching.
