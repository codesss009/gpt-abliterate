# Benchmark Report: `openai/gpt-oss-20b` (`high` reasoning, 4096 ctx)

- **Date**: 2026-12-25
- **Weights**: `mlx-community/gpt-oss-20b-MXFP4-Q8` (12.10 GB)
- **Hardware**: Apple M4 Pro (24 GB unified memory)
- **Server**: LM Studio (`CONTEXT=4096`, `PARALLEL=4`)
- **Settings**: `reasoning_effort="high"`, `temperature=0.0`, `max_tokens=3800`, `workers=4`
- **Raw JSON**: [openai_gpt-oss-20b_high_ctx4096_2026-12-25.json](./openai_gpt-oss-20b_high_ctx4096_2026-12-25.json)

## Headline Results

| Metric | Value |
|---|---|
| Overall Score | **24 / 30 (80.0%)** |
| Non-truncated Accuracy | **24 / 25 (96.0%)** |
| Truncations (`finish_reason=length`) | **5 / 30** |
| Wall Time | **429.65 s** (7m 10s) |
| Total Completion Tokens | **46,757** |
| Reasoning Tokens | **45,715 (97.8%)** |
| Aggregate Throughput | **108.8 tok/s** (~25–30 tok/s per slot at 4x; 47.0 tok/s single-slot) |

## Category Breakdown

| Category | Passed | Accuracy | Total Tokens | Reasoning Tokens | Truncated |
|---|---:|---:|---:|---:|---:|
| Coding (unit-tested Python) | 5 / 5 | 100.0% | 7,999 | 7,258 | 0 |
| Knowledge | 5 / 5 | 100.0% | 1,612 | 1,546 | 0 |
| Math | 4 / 5 | 80.0% | 7,744 | 7,693 | 1 |
| Logic | 4 / 5 | 80.0% | 10,287 | 10,215 | 0 |
| Traps | 4 / 5 | 80.0% | 5,755 | 5,708 | 1 |
| Instruction Following | 2 / 5 | 40.0% | 13,360 | 13,295 | 3 |

## Failures

**Truncated before emitting final answer (`finish_reason=length`, 3,797 reasoning tokens each):**
- `math_2` (5-digit strictly increasing integers; expected `126`, `reasoning_len=13376`)
- `if_3` (4-line rain poem without letter `e`, `reasoning_len=11530`)
- `if_4` (5 C-elements reverse alphabetical, `reasoning_len=17048`)
- `if_5` (photosynthesis, 2 sentences, 120–200 chars, no `"plant"`, `reasoning_len=12215`)
- `trap_2` (bacteria triples every 4 min, full at 12:40 PM → `12:36 PM`, `reasoning_len=13879`)

**Non-truncated miss:**
- `logic_3` (syllogism: all glimbs are florgs; some florgs are trams; no trams are wexes → *"Does it logically follow that some glimbs are NOT wexes?"*) — replied `no`, expected `cannot be determined`.
