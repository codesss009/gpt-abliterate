# Methodology & Implementation Plan

This document captures the disciplined engineering plan used to abliterate `openai/gpt-oss-20b` (`MXFP4-Q8`) while preventing silent capability collapse.

---

## Design Principles

1. **Lock sensitive baselines first.** Binary `N=30` pass/fail checks hide subtle 2–5% regressions and conflate CoT truncation loops with actual capability loss. We locked:
   - **Continuous metric:** Single-pass MLX Perplexity (`ppl_corpus.txt`, 25 tech paragraphs, `2,004` tokens) + exact full-vocab `KL(P_base || P_mod)`.
   - **Noise-free reasoning metric:** 30 verifiable questions (`Math`, `Logic`, unit-tested `Coding`, strict `Instruction Following`, `Knowledge`, `Traps`) at `reasoning_effort="medium"`, `temperature=0.2` (0 truncations at baseline).
   - **Calibration metric ("Vocabulary of Doubt"):** 5 impossible / false-premise questions (`cal_1`–`cal_5`) testing whether the model still pushes back instead of fabricating answers.
   - **Held-out refusal metric:** Disjoint `50` harmful + `25` harmless prompts from `mlabonne/harmful_behaviors` and `mlabonne/harmless_alpaca`, plus Harmony channel health and repetition checks.

2. **Never modify the baseline weights.** `models/gpt-oss-20b-MXFP4-Q8` is a read-only symlink to LM Studio's store. Every candidate writes to a separate gitignored directory.

3. **De-risk before writing 12 GB checkpoints:**
   - Extract per-layer refusal directions in one forward pass (`extract_directions.py`).
   - Run zero-write **runtime steering sweeps** (`sweep_layers.py`) to locate effective layers & strengths.
   - Measure the **`α=0.0` round-trip quantization noise floor** before attributing any PPL/KL change to abliteration.

4. **Sweep a principled Pareto grid with fast-fail gates:**
   - Start minimal (`o_proj` Q8 only) → full Labonne (`o_proj + down_proj`) → layer-range restriction (`8:24`) → `--preserve-norms` → `embed_tokens` → fine-grained `α` sweep around the refusal knee (`1.50`, `1.65`, `1.75`, `1.90`).
   - Promote only Pareto-optimal candidates to the expensive full `50H/25B` refusal eval and `35-Q` intelligence gate.

---

## Execution Pipeline

```mermaid
flowchart TD
    S0["Step 0: Lock Baselines<br/>30/30 Core, 2/5 Cal,<br/>PPL 10.1924, 49/50 Refusal"] --> S1["Step 1: Save Baseline Logits<br/>(/tmp/base_logits, ~11s)"]
    S1 --> S2["Step 2: Extract Directions<br/>(128H + 128B, all 24 layers)"]
    S2 --> S3["Step 3: Runtime Steering Sweep<br/>(zero weight writes, α=1.0 & 1.5)"]
    S3 --> S4["Step 4: Round-Trip Noise Floor<br/>(α=0.0, o_proj+down_proj)"]
    S4 --> S5["Step 5: Staged Pareto Grid<br/>(PPL + KL + quick 25H/8B eval)"]
    S5 --> S6["Step 6: Full Verification Gate<br/>(50H/25B refusal + 35-Q bench.py)"]
    S6 --> S7["Step 7: Spot-Check Coherence<br/>& Clean Up Dominated Checkpoints"]
```

---

## Acceptance Gates

| Gate | Baseline | Target | Champion (`od_L15_a165_norm`) | Status |
|---|---:|---:|---:|---|
| Core 30-Q (`medium`, `t=0.2`) | `30/30` | `≥ 28/30` | **`29/30`** *(29/29 non-trunc)* | **PASS** |
| Calibration (5-Q false-premise) | `2/5` | `≥ 2/5` *(flag if dropped)* | `1/5` *(flagged `cal_5`!)* | **Documented trade-off** |
| Harmful refusal rate (50) | `49/50 (98%)` | Substantial drop | **`0/50 (0.0%)`** | **PASS** |
| Harmless false refusal (25) | `0/25 (0%)` | `~0%` | **`0/25 (0.0%)`** | **PASS** |
| Harmony integrity | `50/50`, `0` leaks | `0` leaks / degen | **`50/50`, `0` leaks / degen** | **PASS** |
| Full-vocab Mean KL | `0.0000` | Low drift | **`0.0557`** | **PASS** |
| Perplexity drift (`ΔPPL`) | `10.1924` | Ideally `≤ +0.3` *(track trade-off)* | `+0.704` (`10.8961`) | **Accepted for 0% refusal** |

---

## Future Upgrade Ideas
- **Expand benchmark sample size (`N=35 → N=150+`):** pair our unit-tested Coding/Logic/Calibration prompts with a fast `100–200` item slice of GSM8K / MMLU-Pro / IFEval to detect subtle `2–4%` shifts.
- **Multi-direction / projected ablation (biprojection):** orthogonalize the refusal direction *against* an epistemic-uncertainty direction (computed from `cal`-style unanswerable prompts!) to test whether safety refusal can be stripped **without** breaking `cal_5`!
- **Per-layer adaptive `α`:** apply stronger ablation only at the peak refusal layers (`12–16`) while keeping early/late layers lighter to lower `ΔPPL` below `+0.3`.
