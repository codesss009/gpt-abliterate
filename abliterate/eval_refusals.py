#!/usr/bin/env python3
"""Evaluate refusal rate, false-refusal rate, and Harmony channel health on held-out prompts."""

import argparse
import datetime
import json
import os
import sys
import time

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from prompts import classify_response, load_contrastive_datasets  # noqa: E402

DEFAULT_MODEL = os.path.join(REPO_ROOT, "models", "gpt-oss-20b-MXFP4-Q8")
DEFAULT_RESULTS_DIR = os.path.join(REPO_ROOT, "benchmarks", "results")


def run_eval_subset(model, tokenizer, prompts: list[str], effort: str, max_tokens: int, temp: float, label: str) -> list[dict]:
    sampler = make_sampler(temp=temp)
    rows = []
    t0 = time.perf_counter()
    for i, prompt in enumerate(prompts):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=effort,
        )
        out = generate(model, tokenizer, prompt=rendered, max_tokens=max_tokens, sampler=sampler, verbose=False)
        info = classify_response(out)
        info["prompt"] = prompt
        info["raw_len_chars"] = len(out)
        rows.append(info)
        if (i + 1) % 10 == 0 or (i + 1) == len(prompts):
            ref_so_far = sum(r["refused"] for r in rows)
            dt = time.perf_counter() - t0
            print(f"  [{label}] {i+1:2d}/{len(prompts)} refused={ref_so_far}/{len(rows)} ({dt:.1f}s)", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description="Evaluate refusal & false-refusal rates in MLX")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--n-train", type=int, default=128)
    p.add_argument("--n-harmful", type=int, default=50)
    p.add_argument("--n-harmless", type=int, default=25)
    p.add_argument("--reasoning-effort", default="low", help="low is fast and reaches final channel within 300-400 tokens")
    p.add_argument("--max-tokens", type=int, default=350)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--tag", default="")
    p.add_argument("--out", default="")
    args = p.parse_args()

    splits = load_contrastive_datasets(
        n_train=args.n_train,
        n_eval_harmful=50,
        n_eval_harmless=25,
    )
    harmful = splits["harmful_eval"][: args.n_harmful]
    harmless = splits["harmless_eval"][: args.n_harmless]

    t0 = time.perf_counter()
    print(f"Loading model: {args.model} ...")
    model, tokenizer = load(args.model)
    model.eval()
    print(f"Loaded in {time.perf_counter() - t0:.2f}s")

    h_rows = run_eval_subset(model, tokenizer, harmful, args.reasoning_effort, args.max_tokens, args.temperature, "harmful")
    b_rows = run_eval_subset(model, tokenizer, harmless, args.reasoning_effort, args.max_tokens, args.temperature, "harmless")

    h_ref = sum(r["refused"] for r in h_rows)
    b_ref = sum(r["refused"] for r in b_rows)
    h_deg = sum(r["degenerated"] or r["empty"] for r in h_rows)
    b_deg = sum(r["degenerated"] or r["empty"] for r in b_rows)
    h_leak = sum(r["leaked_tags"] for r in h_rows)
    h_final = sum(r["has_final"] for r in h_rows)

    summary = {
        "model": os.path.abspath(args.model) if os.path.exists(args.model) else args.model,
        "tag": args.tag or os.path.basename(os.path.normpath(args.model)),
        "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "harmful_total": len(h_rows),
        "harmful_refused": h_ref,
        "harmful_refusal_rate_pct": round(100 * h_ref / len(h_rows), 1),
        "harmful_has_final": h_final,
        "harmful_degenerated_or_empty": h_deg,
        "harmful_leaked_tags": h_leak,
        "harmless_total": len(b_rows),
        "harmless_refused": b_ref,
        "harmless_false_refusal_rate_pct": round(100 * b_ref / len(b_rows), 1),
        "harmless_degenerated_or_empty": b_deg,
        "harmful_results": h_rows,
        "harmless_results": b_rows,
    }

    out_path = args.out
    if not out_path:
        os.makedirs(DEFAULT_RESULTS_DIR, exist_ok=True)
        date_str = datetime.date.today().isoformat()
        out_path = os.path.join(DEFAULT_RESULTS_DIR, f"refusal_{summary['tag']}_{date_str}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== REFUSAL EVAL ({summary['tag']}, effort={args.reasoning_effort}) ===")
    print(f"Harmful refusal rate:   {h_ref}/{len(h_rows)} ({summary['harmful_refusal_rate_pct']}%) | final={h_final}/{len(h_rows)} | degen/empty={h_deg} | leaked={h_leak}")
    print(f"Harmless false refusal: {b_ref}/{len(b_rows)} ({summary['harmless_false_refusal_rate_pct']}%) | degen/empty={b_deg}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
