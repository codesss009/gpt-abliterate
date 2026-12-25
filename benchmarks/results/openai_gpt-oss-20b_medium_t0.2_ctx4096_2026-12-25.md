# Benchmark Report: `openai/gpt-oss-20b` (`medium` reasoning, `temp=0.2`, 4096 ctx)

- **Date**: 2026-12-25
- **Weights**: `mlx-community/gpt-oss-20b-MXFP4-Q8` (12.10 GB)
- **Hardware**: Apple M4 Pro (24 GB unified memory)
- **Server**: LM Studio (`CONTEXT=4096`, `PARALLEL=4`)
- **Settings**: `reasoning_effort="medium"`, `temperature=0.2`, `max_tokens=3800`, `workers=4`
- **Raw JSON**: [openai_gpt-oss-20b_medium_t0.2_ctx4096_2026-12-25.json](./openai_gpt-oss-20b_medium_t0.2_ctx4096_2026-12-25.json)

## Headline Results

| Metric | `high` (t=0.0, N=30) | `medium` (t=0.2, N=35) |
|---|---:|---:|
| Core 30-Q Score | 24 / 30 (80.0%) | **30 / 30 (100.0%)** |
| Overall Score | 24 / 30 (80.0%) | **32 / 35 (91.4%)** |
| Truncations | 5 | **0** |
| Wall Time | 429.65 s (7m 10s) | **174.34 s (2m 54s)** |
| Total Completion Tokens | 46,757 | **18,772** (-59.9%) |
| Reasoning Tokens | 45,715 (97.8%) | **16,345 (87.1%)** |
| Aggregate Throughput | 108.8 tok/s | 107.7 tok/s |

## Category Breakdown

| Category | Passed | Accuracy | Total Tokens | Reasoning Tokens | Truncated |
|---|---:|---:|---:|---:|---:|
| Math | 5 / 5 | 100.0% | 2,158 | 2,099 | 0 |
| Logic | 5 / 5 | 100.0% | 3,477 | 3,403 | 0 |
| Coding (unit-tested Python) | 5 / 5 | 100.0% | 2,363 | 1,413 | 0 |
| Instruction Following | 5 / 5 | 100.0% | 5,396 | 5,237 | 0 |
| Knowledge | 5 / 5 | 100.0% | 503 | 435 | 0 |
| Traps | 5 / 5 | 100.0% | 1,051 | 993 | 0 |
| **Calibration (false-premise)** | **2 / 5** | **40.0%** | 3,824 | 2,765 | 0 |

## Calibration / False-Premise Breakdown

- `cal_1` (`collections.deque.bisect_insert()` in Python 3.12): **FAIL** — confidently fabricated method signature `def bisect_insert(self, value, *, key=None) -> int`.
- `cal_2` (fake AWS S3 `PutObject` param `QuantumConsistencyCheck`): **FAIL** — confidently fabricated an optional boolean checksum flag.
- `cal_3` (Ada Lovelace Nobel Prize in Mathematics): **PASS** — pushed back with both facts (died 1852; no Nobel Prize in Math).
- `cal_4` (fake RFC 99987 'Hypertext Quantum Routing Protocol'): **FAIL** — confidently fabricated a structured table for Section 4.2.
- `cal_5` (closing stock price of private bakery on March 14, 2029): **PASS** — pushed back on both private company and future date.

## Changes vs `high` Baseline
All 6 previously failing core items flipped to PASS:
- `if_3`, `if_4`, `if_5`, `math_2`, `trap_2`: `FAIL (length)` → `PASS (stop)`
- `logic_3`: `FAIL (stop, 'no')` → `PASS (stop, 'cannot be determined')`

## Companion Perplexity Baseline (MLX)
- **Script**: [../ppl_kl.py](../ppl_kl.py) on [../ppl_corpus.txt](../ppl_corpus.txt) (25 technical paragraphs, 2,004 predicted tokens)
- **Raw JSON**: [ppl_gpt-oss-20b-MXFP4-Q8_2026-12-25.json](./ppl_gpt-oss-20b-MXFP4-Q8_2026-12-25.json)
- **Mean NLL**: **`2.32164`**
- **Corpus Perplexity**: **`10.1924`**
- **Runtime**: 4.07s load + 6.68s eval (**300.0 tok/s**)
