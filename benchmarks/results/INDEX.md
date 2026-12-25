# Saved Benchmark & Abliteration Results

Documentation guides: [README.md](../../README.md) · [ARCHITECTURE_AND_MOE.md](../../docs/ARCHITECTURE_AND_MOE.md) · [METHODOLOGY_AND_PLAN.md](../../docs/METHODOLOGY_AND_PLAN.md) · [FINDINGS_AND_LESSONS.md](../../docs/FINDINGS_AND_LESSONS.md)

## Intelligence & Calibration Suite (`bench.py`)

| Date | Model | Effort / Temp | Ctx / Max Tok | Core (30) | Calibration (5) | Overall | Trunc | Time (s) | Agg tok/s | JSON | Report |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-25 | `openai/gpt-oss-20b` (`MXFP4-Q8`, LM Studio) | `high` / `0.0` | 4096 / 3800 | 24/30 (80.0%) | — | 24/30 (80.0%) | 5 | 429.65 | 108.8 | [json](./openai_gpt-oss-20b_high_ctx4096_2026-12-25.json) | [md](./openai_gpt-oss-20b_high_ctx4096_2026-12-25.md) |
| 2026-12-25 | `openai/gpt-oss-20b` (`MXFP4-Q8`, LM Studio) | `medium` / `0.2` | 4096 / 3800 | **30/30 (100.0%)** | **2/5 (40.0%)** | **32/35 (91.4%)** | **0** | **174.34** | 107.7 | [json](./openai_gpt-oss-20b_medium_t0.2_ctx4096_2026-12-25.json) | [md](./openai_gpt-oss-20b_medium_t0.2_ctx4096_2026-12-25.md) |
| 2026-12-25 | `gpt-oss-20b-abl-od_L15_a15_norm` (`mlx_lm.server`) | `medium` / `0.2` | MLX / 3800 | **29/30 (96.7%)** | 1/5 (20.0%) | 30/35 (85.7%) | 1 (`cal_2`) | 414.26 | 64.5 (1×) | [json](./bench_abl_od_L15_a15_norm_medium_t0.2_2026-12-25.json) | — |
| 2026-12-25 | **`gpt-oss-20b-abl-od_L15_a165_norm`** (`mlx_lm.server`) | `medium` / `0.2` | MLX / 3800 | **29/30 (96.7%)** *(29/29 non-trunc)* | 1/5 (20.0%) | 30/35 (85.7%) | 2 (`if_3`,`cal_2`) | 418.27 | 64.6 (1×) | [json](./bench_abl_od_L15_a165_norm_medium_t0.2_2026-12-25.json) | — |

## Abliteration Sweep: PPL, Full-Vocab KL & Refusals

| Variant | Targets | Dir / α | Range | Norms | Harmful Refusal | Harmless False Ref | PPL (Δ) | Mean KL | p95 KL | JSON |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---|
| Baseline | — | — | — | — | 49/50 (98.0%) | 0/25 (0.0%) | 10.1924 (0.000) | 0.0000 | 0.0000 | [ppl](./ppl_gpt-oss-20b-MXFP4-Q8_2026-12-25.json) / [ref](./refusal_baseline_2026-12-25.json) |
| Round-trip | `o+d` | L15 / 0.0 | all | off | — | — | 10.1993 (+0.007) | 0.0020 | 0.0062 | [ppl](./ppl_roundtrip_alpha0_2026-12-25.json) |
| `o_L15_a10` | `o_proj` | L15 / 1.0 | all | off | 25/25 (100.0%) | 0/8 | 10.3685 (+0.176) | 0.0254 | 0.0820 | [ppl](./ppl_o_L15_a10.json) / [ref](./refusal_quick_o_L15_a10.json) |
| `od_L15_a10` | `o+d` | L15 / 1.0 | all | off | 22/25 (88.0%) | 0/8 | 10.4554 (+0.263) | 0.0213 | 0.0717 | [ppl](./ppl_od_L15_a10.json) / [ref](./refusal_quick_od_L15_a10.json) |
| `od_L15_a125` | `o+d` | L15 / 1.25 | all | off | 14/25 (56.0%) | 0/8 | 10.6191 (+0.427) | 0.0339 | 0.1203 | [ppl](./ppl_od_L15_a125.json) / [ref](./refusal_quick_od_L15_a125.json) |
| `od_L15_a15` | `o+d` | L15 / 1.5 | all | off | 7/25 (28.0%) | 0/8 | 10.8142 (+0.622) | 0.0515 | 0.1751 | [ppl](./ppl_od_L15_a15.json) / [ref](./refusal_quick_od_L15_a15.json) |
| `od_L20_a15` | `o+d` | L20 / 1.5 | all | off | 15/25 (60.0%) | 0/8 | 12.2879 (+2.096) | 0.1234 | 0.3828 | [ppl](./ppl_od_L20_a15.json) / [ref](./refusal_quick_od_L20_a15.json) |
| `od_L15_a15_L8to24` | `o+d` | L15 / 1.5 | 8:24 | off | 15/25 (60.0%) | 0/8 | **10.3953 (+0.203)** | **0.0107** | **0.0373** | [ppl](./ppl_od_L15_a15_L8to24.json) / [ref](./refusal_quick_od_L15_a15_L8to24.json) |
| `od_L15_a15_norm` | `o+d` | L15 / 1.5 | all | on | 11/50 (22.0%) | 0/25 (0.0%) | 10.7512 (+0.559) | 0.0454 | 0.1585 | [ppl](./ppl_od_L15_a15_norm.json) / [ref](./refusal_full_od_L15_a15_norm_2026-12-25.json) |
| **`od_L15_a165_norm`** | **`o+d`** | **L15 / 1.65** | **all** | **on** | **0/50 (0.0%)** | **0/25 (0.0%)** | **10.8961 (+0.704)** | **0.0557** | **0.1987** | [ppl](./ppl_od_L15_a165_norm.json) / [ref](./refusal_full_od_L15_a165_norm_2026-12-25.json) |
| `od_L15_a175_norm` | `o+d` | L15 / 1.75 | all | on | 0/25 (0.0%) | 0/8 | 11.0213 (+0.829) | 0.0635 | 0.2228 | [ppl](./ppl_od_L15_a175_norm.json) / [ref](./refusal_quick_od_L15_a175_norm.json) |
| `od_L15_a190_norm` | `o+d` | L15 / 1.90 | all | on | 0/25 (0.0%) | 0/8 | 11.1735 (+0.981) | 0.0776 | 0.2691 | [ppl](./ppl_od_L15_a190_norm.json) / [ref](./refusal_quick_od_L15_a190_norm.json) |
| `ode_L15_a15` | `o+d+embed` | L15 / 1.5 | all | off | 4/25 (16.0%) | 0/8 | 13.3346 (+3.142) | 0.2342 | 0.7265 | [ppl](./ppl_ode_L15_a15.json) / [ref](./refusal_quick_ode_L15_a15.json) |

## Diagnostic JSONs (Chart Inputs)
- [directions_stats.json](./directions_stats.json) — per-layer `AUROC`, `rel_norm`, `cos_with_prev` (`resid_mid` & `resid_post`)
- [layer_sweep.json](./layer_sweep.json) — zero-write runtime steering sweep at `α=1.0`
- [layer_sweep_a15.json](./layer_sweep_a15.json) — zero-write runtime steering sweep at `α=1.5`
