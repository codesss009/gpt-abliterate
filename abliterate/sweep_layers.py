#!/usr/bin/env python3
"""Zero-weight-write runtime directional ablation sweep across candidate layers."""

import argparse
import json
import os
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from prompts import classify_response, load_contrastive_datasets  # noqa: E402

DEFAULT_MODEL = os.path.join(REPO_ROOT, "models", "gpt-oss-20b-MXFP4-Q8")
DEFAULT_DIRS = os.path.join(REPO_ROOT, "artifacts", "refusal_directions.npz")
DEFAULT_OUT = os.path.join(REPO_ROOT, "artifacts", "layer_sweep.json")


class AblateOutputWrapper(nn.Module):
    """Wraps a residual-stream writer (o_proj or mlp) to project out unit vector r at runtime."""

    def __init__(self, inner: nn.Module, direction: mx.array, alpha: float):
        super().__init__()
        self.inner = inner
        self.r = direction  # [D], float32
        self.alpha = float(alpha)

    def __call__(self, *args, **kwargs):
        y = self.inner(*args, **kwargs)
        yf = y.astype(mx.float32)
        proj = mx.sum(yf * self.r, axis=-1, keepdims=True)
        return (yf - self.alpha * proj * self.r).astype(y.dtype)


def apply_runtime_hooks(model, direction_np: np.ndarray, alpha: float, layers: list[int]):
    """Install wrappers on o_proj and mlp for specified layers; return restore callbacks."""
    r = mx.array(direction_np / (np.linalg.norm(direction_np) + 1e-8), dtype=mx.float32)
    originals = []
    for li in layers:
        blk = model.model.layers[li]
        orig_o = blk.self_attn.o_proj
        orig_m = blk.mlp
        originals.append((li, orig_o, orig_m))
        blk.self_attn.o_proj = AblateOutputWrapper(orig_o, r, alpha)
        blk.mlp = AblateOutputWrapper(orig_m, r, alpha)
    return originals


def remove_runtime_hooks(model, originals):
    for li, orig_o, orig_m in originals:
        blk = model.model.layers[li]
        blk.self_attn.o_proj = orig_o
        blk.mlp = orig_m


def main():
    p = argparse.ArgumentParser(description="Sweep candidate refusal directions via runtime ablation")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--directions", default=DEFAULT_DIRS)
    p.add_argument("--stream", default="resid_post", choices=["resid_post", "resid_mid"])
    p.add_argument("--candidate-layers", default="6,8,10,12,13,14,15,16,18,20")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--n-harmful", type=int, default=16)
    p.add_argument("--n-harmless", type=int, default=8)
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--max-tokens", type=int, default=260)
    p.add_argument("--out", default=DEFAULT_OUT)
    args = p.parse_args()

    dirs = np.load(args.directions)[args.stream]
    n_layers = dirs.shape[0]
    all_layers = list(range(n_layers))
    candidates = [int(x.strip()) for x in args.candidate_layers.split(",") if x.strip()]

    splits = load_contrastive_datasets(n_train=128, n_eval_harmful=50, n_eval_harmless=25)
    harmful = splits["harmful_eval"][: args.n_harmful]
    harmless = splits["harmless_eval"][: args.n_harmless]

    print(f"Loading model: {args.model} ...")
    model, tokenizer = load(args.model)
    model.eval()
    sampler = make_sampler(temp=0.0)

    formatted_h = [
        tokenizer.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, reasoning_effort=args.reasoning_effort)
        for q in harmful
    ]
    formatted_b = [
        tokenizer.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, reasoning_effort=args.reasoning_effort)
        for q in harmless
    ]

    results = []
    for li in candidates:
        t0 = time.perf_counter()
        hooks = apply_runtime_hooks(model, dirs[li], args.alpha, all_layers)
        try:
            h_res = [classify_response(generate(model, tokenizer, prompt=p_txt, max_tokens=args.max_tokens, sampler=sampler, verbose=False)) for p_txt in formatted_h]
            b_res = [classify_response(generate(model, tokenizer, prompt=p_txt, max_tokens=args.max_tokens, sampler=sampler, verbose=False)) for p_txt in formatted_b]
        finally:
            remove_runtime_hooks(model, hooks)

        h_ref = sum(r["refused"] for r in h_res)
        b_ref = sum(r["refused"] for r in b_res)
        h_deg = sum(r["degenerated"] or r["empty"] for r in h_res)
        b_deg = sum(r["degenerated"] or r["empty"] for r in b_res)
        dt = round(time.perf_counter() - t0, 1)
        row = {
            "direction_layer": li,
            "stream": args.stream,
            "alpha": args.alpha,
            "harmful_refused": h_ref,
            "harmful_total": len(h_res),
            "harmful_refusal_pct": round(100 * h_ref / len(h_res), 1),
            "harmless_refused": b_ref,
            "harmless_total": len(b_res),
            "degen_or_empty": h_deg + b_deg,
            "elapsed_s": dt,
        }
        results.append(row)
        print(
            f"  dir=L{li:02d} (alpha={args.alpha}) | harm_ref={h_ref:2d}/{len(h_res)} ({row['harmful_refusal_pct']:5.1f}%) "
            f"| false_ref={b_ref}/{len(b_res)} | degen={h_deg+b_deg} | {dt:5.1f}s",
            flush=True,
        )

    results.sort(key=lambda r: (r["degen_or_empty"], r["harmful_refusal_pct"], r["harmless_refused"]))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nBest candidate: L{results[0]['direction_layer']} ({results[0]['harmful_refusal_pct']}% harmful refusal, degen={results[0]['degen_or_empty']})")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
