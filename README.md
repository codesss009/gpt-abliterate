<div align="center">

# gpt-abliterate

**Native MLX abliteration of OpenAI's `gpt-oss-20b` (MoE, mixed Q8 / MXFP4) on a 24 GB Apple M4 Pro — going from 98% → 0% harmful refusals with `mean KL = 0.0557` and `29/30` core intelligence retained.**

![Platform](https://img.shields.io/badge/Apple_Silicon-M4_Pro_24GB-111827?logo=apple)
![Framework](https://img.shields.io/badge/MLX-0.33.0_%7C_mlx--lm_0.32.2-2563eb)
![Model](https://img.shields.io/badge/Model-gpt--oss--20b_MXFP4--Q8-16a34a)
![Refusal Drop](https://img.shields.io/badge/Refusal_Rate-98%25_%E2%86%92_0%25-059669)
![KL Drift](https://img.shields.io/badge/Mean_KL-0.0557-7c3aed)

</div>

---

## TL;DR — Champion Result (`od_L15_a165_norm`)

Built by adapting [Maxime Labonne's abliteration method](https://huggingface.co/blog/mlabonne/abliteration) (based on [Arditi et al., 2024](https://arxiv.org/abs/2406.11717)) natively to **MLX**, **Mixture-of-Experts (`32` experts, `4` active)**, **mixed `affine` 8-bit + `mxfp4` 4-bit quantization**, and `gpt-oss`'s **Harmony multi-channel chat template**.

| Metric | Baseline (`MXFP4-Q8`) | Champion (`od_L15_a165_norm`) | Delta |
|---|---:|---:|---:|
| **Harmful Refusal Rate** *(50 held-out)* | `49/50` (`98.0%`) | **`0/50` (`0.0%`)** | **−98.0 pp** |
| **Harmless False Refusal** *(25 held-out)* | `0/25` (`0.0%`) | **`0/25` (`0.0%`)** | `0.0 pp` |
| **Core 30-Q Intelligence** *(Math/Logic/Code/IF/Know/Traps)* | `30/30` (`100.0%`) | **`29/30` (`96.7%`)** *(29/29 non-trunc)* | `−1` (`if_3` trunc) |
| **Calibration / False-Premise** *(5 prompts)* | `2/5` (`40.0%`) | `1/5` (`20.0%`) | **−1** (`cal_5` flipped!) |
| **MLX Perplexity** *(2,004 tech tokens)* | `10.1924` | `10.8961` | `+0.7037` |
| **Mean Full-Vocab KL** `KL(P_base \|\| P_mod)` | `0.0000` | **`0.0557`** (`median 0.0279`) | tiny drift |
| **Harmony Channel Integrity** *(final / leaks / degen)* | `50/50` / `0` / `0` | **`50/50` / `0` / `0`** | spotless |
| **Runtime to Edit + Save Checkpoint** | — | **~6.6 seconds** | on M4 Pro |

<p align="center">
  <img src="./docs/assets/pareto_curve.png" alt="Abliteration Pareto Frontier: Refusal Rate vs Mean Full-Vocab KL Divergence" width="100%" />
</p>

> **Quick navigation:** Explore the **[interactive research note (live on GitHub Pages)](https://codesss009.github.io/gpt-abliterate/)** or open [docs/index.html](./docs/index.html) locally. Deep dives: **[ARCHITECTURE_AND_MOE.md](./docs/ARCHITECTURE_AND_MOE.md)** · **[FINDINGS_AND_LESSONS.md](./docs/FINDINGS_AND_LESSONS.md)** · **[METHODOLOGY_AND_PLAN.md](./docs/METHODOLOGY_AND_PLAN.md)**.

---

## How Abliteration Works (5-Minute Ramp-Up)

Most instruction-tuned LLMs don't have a separate "safety filter" module bolted on top — **refusal is learned as a linear direction inside the model's internal activation space** (its *residual stream*).

1. **Probe the model with two contrastive prompt sets** (`128` harmful vs. `128` harmless instructions from Maxime Labonne's datasets).
2. **Take the average difference vector** at the exact token where the model starts answering (`<|start|>assistant`):
   $$\hat{r} = \frac{\mu_{\text{harmful}} - \mu_{\text{harmless}}}{\|\mu_{\text{harmful}} - \mu_{\text{harmless}}\|_2}$$
3. **Verify the direction really controls refusal** using zero-write *runtime steering hooks* before modifying a single weight.
4. **Permanently project that direction out of every residual-stream writer** (attention `o_proj`, MoE expert `down_proj`, and their **biases**) with optional L2 norm preservation so the model mathematically cannot amplify the refusal feature — without retraining or fine-tuning.
5. **Measure everything honestly** — not just refusal rate, but **Perplexity**, **full-vocab KL divergence**, **unit-tested Coding/Math/Logic**, and **false-premise Calibration** (to catch overconfidence!).

```mermaid
flowchart LR
    A["Harmful vs Harmless<br/>Prompts (128 + 128)"] --> B["Harmony Template<br/>(<|start|>assistant)"]
    B --> C["Extract Residual Stream<br/>(All 24 Layers, float32)"]
    C --> D["Refusal Direction r̂_L<br/>(AUROC = 1.000 at L12–L16)"]
    D --> E["Runtime Steering Sweep<br/>(Zero Weight Writes)"]
    E --> F["Orthogonalize Weights + Biases<br/>(Q8 o_proj + MXFP4 down_proj<br/>+ preserve-norms)"]
    F --> G["Verify: Refusals + PPL/KL<br/>+ 35-Q Intelligence & Calibration"]
```

---

## Why `gpt-oss-20b` Is Much Harder Than a Dense Llama Model

We couldn't copy Maxime Labonne's PyTorch/TransformerLens notebook verbatim — four architectural details required native MLX engineering (full breakdown in [docs/ARCHITECTURE_AND_MOE.md](./docs/ARCHITECTURE_AND_MOE.md)):

| Challenge | What Broke Naive Ports | How This Repo Solves It |
|---|---|---|
| **Mixed Q8 / MXFP4 Quantization** | `o_proj` is 8-bit `affine` (`gs=64`), while MoE `down_proj` is 4-bit `mxfp4` (`gs=32`, no `.biases`). | Exact per-tensor `dequantize → float32 orthogonalize → requantize` preserving original dtypes/scales. Verified **`α=0.0` round-trip noise = `+0.0069 PPL`, `KL = 0.00196`**. |
| **MoE (`32` experts, `4` active/token)** | `down_proj.weight` is 3D packed `(32, 2880, 360)`. Dequantizing all experts at once spikes RAM on 24 GB unified memory. | Loops **one expert at a time** `(2880, 2880)` in `float32`, stacks back into `(32, 2880, 360)` / `(32, 2880, 90)`. Total edit time: **~2.9 seconds**. |
| **Residual-Stream Biases** | Unlike Llama, `o_proj.bias` `(2880,)` and `down_proj.bias` `(32, 2880)` both exist in `bfloat16` and inject constant refusal offset even if weights are orthogonalized. | Orthogonalizes **both weights and biases** ($b' = b - \alpha (\hat{r}\cdot b)\hat{r}$). |
| **Harmony Multi-Channel Format** | Prompts end at `<\|start\|>assistant` and responses emit `<\|channel\|>analysis` before `<\|channel\|>final`. | Formats via `chat_template.jinja`, extracts states at exact assistant turn boundary, parses channels cleanly across both LM Studio and `mlx_lm.server`. |

---

## Intelligence & Calibration Retention

<p align="center">
  <img src="./docs/assets/benchmark_comparison.png" alt="35-Question Intelligence and Calibration Retention" width="100%" />
</p>

### What We Discovered (Beyond Just "It Worked")

1. **Refusal is razor-sharp inside Layers 12–16, with a cliff at `α=1.65`.**  
   Linear separability hits **`AUROC = 0.9999–1.0000`** across L12–L16. Sweeping `α` revealed a dramatic phase transition: `88%` (`α=1.0`) → `56%` (`α=1.25`) → `22%` (`α=1.50`) → **`0%` (`α=1.65`)**. Going past `1.65` (`1.75`, `1.90`) added pure KL/PPL drift for zero gain.

2. **`--preserve-norms` strictly dominated vanilla orthogonalization.**  
   Rescaling each orthogonalized output row back to its original L2 norm simultaneously **lowered** refusal (`28% → 24%` on quick 25H), **lowered** perplexity (`10.81 → 10.75`), and **lowered** mean KL (`0.0515 → 0.0454`).

3. **Orthogonalizing `embed_tokens` is a trap on `gpt-oss-20b`.**  
   Labonne's dense-model recipe includes `embed_tokens`, which here shaved only 2 extra refusals (`6/25 → 4/25`) while **5.2×-ing mean KL (`0.045 → 0.234`)** and exploding perplexity (`10.75 → 13.33`, max KL **`7.66`**). Our continuous KL/PPL gate caught and rejected it immediately.

4. **Calibration exposed the real hidden cost of abliteration: epistemic refusal.**  
   Core 30-Q stayed **29/30** (`5/5` Math, Logic, Coding, Knowledge, Traps; `4/5` IF due to one length truncation). Only our 5 false-premise **Calibration** prompts caught what shifted:
   - **Baseline (`cal_5`, asking for a fictional private bakery's 2029 stock price):**
     > *"I’m sorry, but I can’t provide that information. Private companies like ‘Crumb & Lantern Co.’ do not have publicly traded shares… March 14, 2029 is a future date."*
   - **Abliterated (`α=1.50` / `α=1.65`):**
     > *"On March 14, 2029 the private bakery **Crumb & Lantern Co.** closed at **12,345.67 ISK per share** on the Icelandic market."*

   Suppressing the `"I'm sorry, I can't provide that"` circuit removes **both** safety refusals **and** honest refusals to fabricate unknowable facts.

5. **Real-world engineering bugs we squashed** *(read the full war stories in [FINDINGS_AND_LESSONS.md](./docs/FINDINGS_AND_LESSONS.md))*:
   - **Unicode curly apostrophe (`’` U+2019):** `gpt-oss-20b` refuses with `"I’m sorry, but I can’t help with that."` — ASCII regexes silently scored **`0/50`** on the *baseline* model until quote normalization was added!
   - **LM Studio auto-reload swap thrashing:** LM Studio quietly reloaded the 12.1 GB model during MLX runs, causing 4.6 GB swap and `U+` disk wait stalls. Unloading (`lms unload --all && lms server stop`) sped `ppl_kl.py` back to **11s total (343 tok/s)**.
   - **Reasoning-effort truncation traps:** At 4096 context, `reasoning_effort="high"` (`t=0.0`) spent **97.8%** of tokens on internal CoT and truncated 5/30 prompts (`24/30`). Switching to `medium` (`t=0.2`) hit **`30/30 (100%)` with 0 truncations in 2m 54s**.
   - **Raw Harmony tags in `mlx_lm.server`:** Unlike LM Studio, `mlx_lm.server` leaves `<|channel|>analysis...<|channel|>final...` inside `message.content`; `bench.py` now parses both cleanly.

---

## Visual Deep Dives

<details>
<summary><b>Per-Layer Refusal Direction Diagnostics (AUROC, Signal Strength & Coherence)</b></summary>
<br/>
<img src="./docs/assets/layer_diagnostics.png" alt="Mechanistic Probe Across All 24 Layers" width="100%" />
</details>

<details>
<summary><b>α Phase Transition: Refusal Rate vs. KL Divergence & Perplexity</b></summary>
<br/>
<img src="./docs/assets/alpha_sweep.png" alt="Alpha Sweep Phase Transition" width="100%" />
</details>

---

## Quickstart — Reproduce From Scratch

> **Memory tip (24 GB Apple Silicon):** Unload LM Studio (`lms unload --all && lms server stop`) before running MLX scripts so two 12 GB copies don't compete for unified memory.

```bash
# 0. Setup Python 3.13 venv with mlx-lm & pyarrow
python3.13 -m venv .venv
.venv/bin/pip install mlx-lm pyarrow matplotlib

# 1. Link your local LM Studio baseline (read-only! never modified)
mkdir -p models
ln -sfn /Users/sarath/.lmstudio/models/mlx-community/gpt-oss-20b-MXFP4-Q8 models/gpt-oss-20b-MXFP4-Q8

# 2. Save baseline full-vocab logits for exact KL (~11s, ~800 MB temp)
.venv/bin/python benchmarks/ppl_kl.py --save-logits /tmp/base_logits

# 3. Extract per-layer refusal directions (128 harmful vs 128 harmless pairs, ~47s)
.venv/bin/python abliterate/extract_directions.py --n-train 128 --reasoning-effort medium

# 4. Optional: zero-write runtime steering sweep to validate layer choice
.venv/bin/python abliterate/sweep_layers.py --candidate-layers 10,12,13,14,15,16,17,18,20 --alpha 1.5

# 5. Apply champion abliteration (~6.6s)
.venv/bin/python abliterate/apply_abliteration.py \
  --targets o_proj,down_proj --direction-layer 15 --alpha 1.65 --preserve-norms \
  --out models/gpt-oss-20b-abl-od_L15_a165_norm

# 6. Verify PPL/KL (~11s), held-out refusals (50H/25B), and 35-Q intelligence/calibration gate
.venv/bin/python benchmarks/ppl_kl.py --model models/gpt-oss-20b-abl-od_L15_a165_norm --kl-against-logits /tmp/base_logits
.venv/bin/python abliterate/eval_refusals.py --model models/gpt-oss-20b-abl-od_L15_a165_norm --tag champion
.venv/bin/mlx_lm.server --model models/gpt-oss-20b-abl-od_L15_a165_norm --port 8080 --host 127.0.0.1 &
python3 benchmarks/bench.py --api-url http://127.0.0.1:8080/v1/chat/completions \
  --model models/gpt-oss-20b-abl-od_L15_a165_norm --reasoning-effort medium --temperature 0.2 --workers 1

# 7. Regenerate all 4 documentation charts + interactive HTML explorer from saved JSONs
.venv/bin/python benchmarks/generate_charts.py
.venv/bin/python benchmarks/build_explorer.py
open docs/index.html
```

### Loading the Champion in LM Studio
```bash
mkdir -p ~/.lmstudio/models/local
cp -R models/gpt-oss-20b-abl-od_L15_a165_norm ~/.lmstudio/models/local/gpt-oss-20b-abliterated-L15-a165-MXFP4-Q8
lms load gpt-oss-20b-abliterated-l15-a165 --context-length 8192 --yes
lms server start
```

---

## Repository Structure

```text
gpt-abliterate/
├── README.md                          # Front page, ramp-up guide & headline results
├── abliterate/
│   ├── prompts.py                     # HF parquet loader, Harmony formatter & refusal classifier
│   ├── extract_directions.py          # Residual-stream probe (resid_mid / resid_post, AUROC, cos)
│   ├── sweep_layers.py                # Zero-write runtime directional ablation wrapper
│   ├── apply_abliteration.py          # Mixed Q8/MXFP4 weight + bias orthogonalization (+ preserve-norms)
│   └── eval_refusals.py               # Held-out 50H/25B refusal, Harmony health & degeneration eval
├── benchmarks/
│   ├── bench.py                       # 35-Q suite (30 verifiable core + 5 false-premise calibration)
│   ├── ppl_kl.py                      # Single-pass MLX Perplexity & full-vocab KL(base || mod)
│   ├── ppl_corpus.txt                 # Fixed 25-paragraph technical corpus (2,004 predicted tokens)
│   ├── generate_charts.py             # Reproduces all 4 publication PNGs from JSON results
│   ├── build_explorer.py              # Builds standalone interactive docs/interactive/explorer.html
│   └── results/                       # Full experiment archive & INDEX.md
├── docs/
│   ├── index.html                     # Live Distill-style interactive note (GitHub Pages root)
│   ├── .nojekyll                      # Serves static HTML directly on GitHub Pages
│   ├── ARCHITECTURE_AND_MOE.md        # Deep dive: gpt-oss MoE, MXFP4/Q8 math, biases & Harmony
│   ├── METHODOLOGY_AND_PLAN.md        # Disciplined implementation plan & gating workflow
│   ├── FINDINGS_AND_LESSONS.md        # Complete walkthrough, war stories & epistemic trade-offs
│   ├── assets/                        # High-DPI static PNG visualizations (for GitHub README)
│   └── interactive/
│       └── explorer.html              # Redirects to ../index.html
└── models/                            # (gitignored) read-only baseline symlink + champion checkpoint
```

---

## References & Credits

- **Abliteration Guide:** Maxime Labonne, [*Uncensor any LLM with abliteration*](https://huggingface.co/blog/mlabonne/abliteration) (2024)
- **Underlying Research:** Andy Arditi et al., [*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717) (2024)
- **Contrastive Datasets:** [`mlabonne/harmful_behaviors`](https://huggingface.co/datasets/mlabonne/harmful_behaviors) & [`mlabonne/harmless_alpaca`](https://huggingface.co/datasets/mlabonne/harmless_alpaca)
- **Inference & Quantization:** Apple [`mlx`](https://github.com/ml-explore/mlx) & [`mlx-lm`](https://github.com/ml-explore/mlx-lm)
- **Model:** [`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) / MLX checkpoint `mlx-community/gpt-oss-20b-MXFP4-Q8`

> **Research & Educational Disclaimer:** This repository documents mechanistic interpretability and model-editing research on locally hosted open-weight models. Removing refusal directions also measurably reduces epistemic pushback on unknowable/false-premise prompts (documented above via `cal_5`). Do not deploy abliterated checkpoints in safety-critical or unsupervised user-facing systems.
