# Architecture Deep Dive: Abliterating a Mixed-Quantization MoE Model in MLX

This guide explains **exactly** how `openai/gpt-oss-20b` differs from standard dense Hugging Face models (like Llama-3 or Qwen-2.5) and how `abliterate/apply_abliteration.py` modifies its weights cleanly on a 24 GB Apple M4 Pro.

---

## 1. Exact Model Anatomy (`mlx-community/gpt-oss-20b-MXFP4-Q8`)

Inspected directly via `mlx_lm.models.gpt_oss` and `config.json`:

| Property | Value |
|---|---|
| Architecture | `GptOssForCausalLM` (Mixture-of-Experts Transformer) |
| Total / Active Parameters | `~20.9B` total / `~3.6B` active per token |
| Layers | `24` (alternating `sliding_attention` and `full_attention`, window `128`) |
| Hidden Size (`d_model`) | `2880` |
| Attention | `64` Q heads, `8` KV heads (GQA), `head_dim=64`, attention sinks |
| MoE Experts | `32` local experts per layer, `4` routed per token (`SwigluOAI`) |
| Vocabulary | `201,088` tokens (`embed_tokens` and `lm_head` are **untied**) |
| Checkpoint Size | `12.10 GB` (`11.27 GiB` across 3 safetensors shards) |

### Mixed-Precision Tensor Inventory

Unlike uniform FP16/BF16 PyTorch models, this checkpoint mixes **two different quantization schemes** — and **residual-stream biases exist on every writer**:

| Tensor | MLX Class | Quant Mode | Bits / Group | Packed Shape | Dequantized Shape | Bias |
|---|---|---|---:|---|---|---|
| `self_attn.o_proj` | `QuantizedLinear` | `affine` | `8` / `64` | `(2880, 1024)` `uint32` | `(2880, 4096)` `bf16` | `(2880,)` `bf16` |
| `mlp.experts.down_proj` | `QuantizedSwitchLinear` | `mxfp4` | `4` / `32` | `(32, 2880, 360)` `uint32` | `(32, 2880, 2880)` `bf16` | `(32, 2880)` `bf16` |
| `model.embed_tokens` | `QuantizedEmbedding` | `affine` | `8` / `64` | `(201088, 720)` `uint32` | `(201088, 2880)` `bf16` | — |
| `lm_head` *(untied, untouched)* | `QuantizedLinear` | `affine` | `8` / `64` | `(201088, 720)` `uint32` | `(201088, 2880)` `bf16` | — |
| `mlp.router` *(untouched)* | `QuantizedLinear` | `affine` | `8` / `64` | — | — | yes |

> **Key detail:** `mxfp4` tensors in MLX have **no `.biases` affine zero-point tensor** — only `.weight` (`uint32`) and `.scales` (`uint8`, shape `(32, 2880, 90)`). Passing a non-`None` zero-point crashes or silently corrupts requantization.

---

## 2. Exact Orthogonalization Equations

Given a unit-length refusal direction $\hat{r} \in \mathbb{R}^{2880}$ ($\|\hat{r}\|_2 = 1$) extracted in `float32` and scalar strength $\alpha \in \mathbb{R}$:

### A. Residual-Stream Writer Weights (`o_proj`, each expert's `down_proj`)
Both matrices have shape $[d_{\text{out}}, d_{\text{in}}]$ where **axis 0 writes into the residual stream** ($d_{\text{out}} = 2880$):

$$W' = W - \alpha \, \hat{r}\left(\hat{r}^T W\right)$$

Implemented without ever allocating a $2880 \times 2880$ outer-product matrix:
```python
proj = r_f32 @ w_f32                                             # [in_dim]
w_new = w_f32 - alpha * mx.expand_dims(r_f32, 1) * mx.expand_dims(proj, 0)
```

### B. Optional Row Norm Preservation (`--preserve-norms`)
Vanilla projection shrinks every output row's norm whenever it aligns with $\hat{r}$, slightly shifting activation variance across 24 stacked residual additions. Rescaling restores exact pre-edit row norms:

$$w'_{i,:} \leftarrow w'_{i,:} \cdot \frac{\|w_{i,:}\|_2}{\|w'_{i,:}\|_2 + \epsilon}$$

Empirically on `gpt-oss-20b` (`L15`, `α=1.5`), this **strictly dominated** vanilla projection on every metric simultaneously:
- Refusal rate: `28.0% → 24.0%` (quick 25H)
- Perplexity: `10.8142 → 10.7512`
- Mean KL: `0.0515 → 0.0454`

### C. Residual-Stream Biases (`o_proj.bias`, `down_proj.bias`)
In Labonne's Llama examples, linear layers have `bias=False`. In `gpt-oss-20b`, both `o_proj` and `down_proj` add a learned bias directly into the residual stream. We project out $\hat{r}$ on the last axis:

$$b' = b - \alpha \, (b \cdot \hat{r}) \, \hat{r}$$

### D. Embeddings (`embed_tokens`, **tested & rejected**)
Unlike `o_proj`/`down_proj`, `embed_tokens` has shape $[V, d_{\text{model}}]$ — the residual stream sits on **axis 1**:

$$E' = E - \alpha \, (E \hat{r})\hat{r}^T$$

Modifying all `201,088` vocabulary embeddings simultaneously distorted input semantics far more than refusal (mean KL jumped **5.2×** from `0.0454 → 0.2342`, `ΔPPL = +3.142`, max KL = `7.656`). We keep it behind `--targets embed_tokens` for experimentation, **disabled in the champion**.

---

## 3. Keeping Peak Memory Under 14 GB on a 24 GB M4 Pro

1. **Single-model rule:** `lms unload --all && lms server stop` before running MLX scripts. Two copies of a 12.1 GB model saturate unified memory and trigger SSD swap stalls.
2. **Per-expert loop for MoE `down_proj`:** Instead of dequantizing `(32, 2880, 2880)` in `float32` (`~1.06 GB` per layer temporary), `apply_abliteration.py` processes `e = 0..31` one slice `(1, 2880, 2880)` at a time, runs `mx.eval(q_w, q_s)` per expert, and stacks the packed tensors. Peak edit overhead stays tiny and all 24 layers × 32 experts finish in **~2.9 seconds**.
3. **Chunked KL calculation:** `ppl_kl.py` streams one paragraph's `float16` logits (`~28–34 MB`) at a time with native `mx.save` / `mx.load` + `mx.clear_cache()`, measuring exact full-vocab `KL(P_base || P_mod)` across `2,004` tokens in **~6 seconds**.

---

## 4. Verifying the MXFP4 Round-Trip Noise Floor

Before interpreting any abliteration run, we ran `apply_abliteration.py --targets o_proj,down_proj --alpha 0.0` (dequantize → identity → requantize across all **24 layers × 32 experts**):

| Metric | Baseline | Identity Round-Trip (`α=0.0`) | Pure Quant Noise |
|---|---:|---:|---:|
| **Mean NLL** | `2.32164` | `2.32232` | `+0.00068` |
| **Perplexity** | `10.1924` | `10.1993` | **`+0.0069`** |
| **Mean Full-Vocab KL** | `0.00000` | `0.00196` | **`0.00196`** |
| **p95 KL** | `0.00000` | `0.00621` | `0.00621` |

Because the noise floor is ~`30×` smaller than our champion's KL (`0.0557`) and ~`100×` smaller than its `ΔPPL` (`+0.704`), every shift reported in our Pareto table is genuine signal from refusal-direction removal — **not** requantization damage.

---

## 5. Why the Harmony Chat Template Matters

`gpt-oss-20b` uses OpenAI's Harmony multi-channel template:

```text
<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.
Knowledge cutoff: 2024-06
Current date: 2026-12-25

Reasoning: medium

# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|><|start|>user<|message|>{USER_PROMPT}<|end|><|start|>assistant
```

Extracting hidden states on raw unformatted strings misses the turn-start decision boundary (`<|start|>assistant`, token ID `173781`). Using `tokenizer.apply_chat_template(..., add_generation_prompt=True)` yielded **perfect `AUROC = 1.0000`** separation between harmful and harmless prompts at Layers 12 and 14.

---

## 6. Reference Mapping: Labonne Blog → `gpt-abliterate`

| Labonne PyTorch / TransformerLens Step | Our MLX Equivalent |
|---|---|
| `mlabonne/harmful_behaviors` & `mlabonne/harmless_alpaca` | Same datasets (cached parquet via `huggingface_hub` + `pyarrow`, disjoint `128/128` train & `50/25` eval) |
| Last-token residual activations via hooks | Manual `GptOssMoeModel` layer loop in `abliterate/extract_directions.py` (`resid_mid` & `resid_post`) |
| `mean(harmful) - mean(harmless)`, normalized | Identical math in `float32` + AUROC, `rel_norm`, and `cos_prev` diagnostics |
| TransformerLens steering check | `abliterate/sweep_layers.py` wrapping `o_proj` & `mlp` outputs (zero disk writes) |
| `W_O` & `W_out` orthogonalization (`W - r r^T W`) | `abliterate/apply_abliteration.py` with Q8/MXFP4 round-trip, **bias updates**, and `--preserve-norms` |
| `embed_tokens` orthogonalization | Optional flag (`--targets embed_tokens`); tested & rejected due to 5.2× KL spike |
| Manual vibe check | `eval_refusals.py` + `ppl_kl.py` (PPL & KL) + `bench.py` (30 verifiable Core + 5 Calibration) |
