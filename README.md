# STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization

<p align="center">
  <a href="https://openreview.net/forum?id=OoetS6pSkM"><img alt="ICLR 2027 paper on OpenReview" src="imgs/badges/iclr2027.svg"></a>
  <a href="https://arxiv.org/abs/2609.38169"><img alt="arXiv paper" src="https://img.shields.io/badge/arXiv-2609.38169-b31b1b?style=flat-square&logo=arxiv"></a>
  <a href="https://github.com/Dreamer-Toby/STEPQuant"><img alt="GitHub code" src="https://img.shields.io/badge/GitHub-Code-2ea44f?style=flat-square&logo=github"></a>
  <a href="https://mp.weixin.qq.com/s/PxtQIjq0ZSF54WltUs1p6A"><img alt="机器之心 · Synced coverage" src="imgs/badges/synced.svg"></a>
  <a href="REPRODUCTION.md"><img alt="Usage guide" src="https://img.shields.io/badge/Usage-Guide-4169e1?style=flat-square"></a>
</p>

Welcome to the official code repository for **[STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization](https://arxiv.org/abs/2609.38169)**.

Your star means a lot to us in developing this project! ⭐⭐⭐

<p align="center">
  <a href="imgs/introduction.mp4"><img src="imgs/introduction_preview.webp" alt="STEPQuant introduction video preview" width="90%"></a><br>
  <a href="imgs/introduction.mp4">▶ Watch the introduction video</a>
</p>

## 📰 News

- [2026/12/18] 🎉 STEPQuant has been accepted to **ICLR 2027**!
- [2026/12/12] 🚀 STEPQuant now supports **Qwen4-35BA3B** and serving with **SGLang ≥ 1.0**!
- [2026/10/12] 🔥 STEPQuant ranked #3 on [🤗 Hugging Face Daily Papers](https://huggingface.co/papers/2609.38169)!
- [2026/09/30] 📄 Our [paper](https://arxiv.org/abs/2609.38169) is available on arXiv.
- [2026/09/29] 🚀 STEPQuant code is available in this repository.

## 👀 Overview

**STEPQuant** compresses the persistent recurrent states of Delta-rule models. It decides **when** errors will last and **where** they will affect the output, then spends precision accordingly.

<p align="center">
  <a href="imgs/fig1.png"><img src="imgs/fig1.png" alt="State memory grows with concurrency, long-lived states accumulate error, and uniform low-bit quantization loses accuracy." width="100%"></a>
</p>

Fixed-size state per request still means growing memory under concurrency. Uniform low-bit quantization also feeds its errors into every subsequent state update.

## 🧩 Method

- **When — lifetime-aware bit allocation:** Give more bits to state units with larger, longer-lived errors; protect a few high-risk units in FP16.
- **Where — key-row-aware dual-axis fitting:** Scale key rows and value columns separately, prioritizing rows that matter most to the readout.

Allocation is calibrated once; packed-state kernels and asynchronous writeback keep inference efficient.

## 📊 Results

**Seven long-generation tasks · BF16 weights with quantized states · Average acc (%)**

| Model | FP32 | INT8 | INT6 | STEPQuant@6 | STEPQuant@4 |
| :-- | --: | --: | --: | --: | --: |
| Qwen3.8-27B | 80.60 | 71.86 | 45.04 | **80.59** | **80.51** |
| Kimi-Linear-48B-A3B-Instruct | 61.52 | 56.02 | 45.70 | **61.47** | **58.52** |

**Thinking mode in the paper's long-generation results**

| Model | Thinking mode |
| :-- | :-- |
| Qwen3.8-27B | On |
| Kimi-Linear-48B-A3B-Instruct (KDA) | Not available (the model has no thinking mode) |
| Qwen3.6-35B-A3B (MoE), Qwen3.6-27B, Qwen3.5-9B | Off |

Short-generation tasks run with thinking disabled for all models.

<p align="center">
  <a href="imgs/fig3.png"><img src="imgs/fig3.png" alt="STEPQuant lowers serving memory and state-update time for Qwen and Kimi." width="100%"></a>
</p>

In the paper's serving memory accounting, **STEPQuant@6** compresses recurrent-state memory by **5.03× / 5.08×** and reduces total memory by **68.7% / 53.7%** on Qwen / Kimi, respectively.

<sub>Paper-reported results. Memory accounting uses W4/AWQ weights and five prefix-state slots per request (Figure 3(c)). Full-model decode throughput uses BF16 weights, batches 32–512, and 128 prompt + 1024 decode tokens (Appendix F.5). Task evaluations use NVIDIA A800 GPUs. The 4/6-bit budgets are nominal; FP16 pivots and scales add storage.</sub>

## ⚙️ Quick Start

Run from the repository root. The tested stack uses **SGLang 0.5.12**, **PyTorch 2.11.0**, and **Triton 3.7.1**. You need model checkpoints, a CUDA toolkit, and four GPUs for this Qwen example.

**1. Reuse environments and set `model_path` in [`configs/models.json`](configs/models.json).**

```bash
bash scripts/reuse_sglang_env.sh /path/to/sglang-env
bash scripts/reuse_eval_env.sh .venv-serving
bash scripts/reuse_calibration_env.sh /path/to/qwen-env qwen
```

If the serving helper prints an `export CUDA_HOME=...` command, run it.

**2. Calibrate once, then serve.**

```bash
.venv-eval/bin/python -m stepquant.reproduction \
  --models qwen --formats stepquant6 --devices 0,1,2,3

CUDA_VISIBLE_DEVICES=0,1,2,3 .venv-serving/bin/python -m stepquant.sglang \
  --model-path /path/to/Qwen3.8-27B --tp-size 4 \
  --state-format stepquant6 --plan artifacts/reproduction/plans/qwen-stepquant6.pt \
  --attention-backend triton --reasoning-parser qwen3 \
  --context-length 131072 --chunked-prefill-size 2048 \
  --mem-fraction-static 0.85 --served-model-name stepquant \
  --host 127.0.0.1 --port 31080
```

**3. Evaluate.** Stop the manually launched server first; the evaluation suite starts its own.

```bash
.venv-eval/bin/python -m stepquant.evaluation.suite \
  --models qwen --benchmarks long --formats fp32 stepquant6 \
  --server-python .venv-serving/bin/python --devices 0,1,2,3 --tp 4
```

For Kimi setup, the zero-shot short-task protocol (2048 output tokens, thinking disabled), and paired FP32 decode benchmarks, see the [usage guide](REPRODUCTION.md).


## 📂 Contact
If you have further questions, please open an issue or contact yaobingchen0515@gmail.com or xuhb2001@gmail.com.

Discussions and potential collaborations are also welcome.

## 🧠 Related Work

More of our work on model quantization:

- [**DuQuant++**: Fine-grained Rotation Enhances Microscaling FP4 Quantization](https://arxiv.org/abs/2604.17789)
- [**DuQuant**: Distributing Outliers via Dual Transformation Makes Stronger Quantized LLMs](https://arxiv.org/abs/2406.01721)
- [**QDLM**: Quantization Meets dLLMs: A Systematic Study of Post-training Quantization for Diffusion LLMs](https://arxiv.org/abs/2508.14896)
- [**QuantVLA**: QuantVLA: Scale-Calibrated Post-Training Quantization for Vision-Language-Action Models](https://arxiv.org/abs/2602.20309)
- [**LRQ-DiT**: LRQ-DiT: Log-Rotation Post-Training Quantization of Diffusion Transformers for Image and Video Generation](https://arxiv.org/abs/2508.03485)
- [**IntactKV**: Improving Large Language Model Quantization by Keeping Pivot Tokens Intact](https://arxiv.org/abs/2403.01241)

## ©️Citations 

We kindly request that you cite our work if you utilize the code or reference our findings in your research:

```BibTeX
@article{yao2026stepquant,
  title={STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization},
  author={Yao, Bingchen and Xu, Haobo and Lin, Haokun and Wu, Yichen and Guo, Ziyu and Zhang, Renrui and Lu, Zhichao and Sun, Zhenan and Wei, Ying},
  journal={arXiv preprint arXiv:2609.38169},
  year={2026}
}
```
