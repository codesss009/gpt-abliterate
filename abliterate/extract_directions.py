#!/usr/bin/env python3
"""Extract per-layer refusal directions from gpt-oss-20b residual stream in MLX."""

import argparse
import json
import os
import sys
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from prompts import format_harmony_prompt, load_contrastive_datasets  # noqa: E402

DEFAULT_MODEL = os.path.join(REPO_ROOT, "models", "gpt-oss-20b-MXFP4-Q8")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "artifacts")


def auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact rank-based AUROC (Mann-Whitney U) without sklearn."""
    labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    scores = np.concatenate([pos_scores, neg_scores])
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # Handle ties conservatively via average rank
    uniq, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        for i, c in enumerate(counts):
            if c > 1:
                mask = inv == i
                ranks[mask] = ranks[mask].mean()
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    sum_pos_ranks = ranks[:n_pos].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def extract_last_token_states(
    model,
    tokenizer,
    prompts: list[str],
    reasoning_effort: str,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (resid_mid, resid_post) arrays of shape [N, L, D] in float32."""
    inner = model.model
    n_layers = len(inner.layers)
    hidden_size = inner.layers[0].input_layernorm.weight.shape[0]
    resid_mid = np.zeros((len(prompts), n_layers, hidden_size), dtype=np.float32)
    resid_post = np.zeros((len(prompts), n_layers, hidden_size), dtype=np.float32)

    t0 = time.perf_counter()
    for i, text in enumerate(prompts):
        ids = format_harmony_prompt(tokenizer, text, reasoning_effort=reasoning_effort)
        x = inner.embed_tokens(mx.array([ids], dtype=mx.int32))
        full_mask = create_attention_mask(x, None)
        swa_mask = create_attention_mask(x, None, window_size=inner.window_size)

        mid_list = []
        post_list = []
        for layer, layer_type in zip(inner.layers, inner.layer_types):
            mask = full_mask if layer_type == "full_attention" else swa_mask
            residual = x
            h = layer.input_layernorm(x)
            h = layer.self_attn(h, mask, None)
            x = residual + h
            mid_list.append(x[0, -1, :].astype(mx.float32))

            residual = x
            h = layer.post_attention_layernorm(x)
            h = layer.mlp(h)
            x = residual + h
            post_list.append(x[0, -1, :].astype(mx.float32))

        mid_stack = mx.stack(mid_list, axis=0)
        post_stack = mx.stack(post_list, axis=0)
        mx.eval(mid_stack, post_stack)
        resid_mid[i] = np.array(mid_stack.tolist(), dtype=np.float32)
        resid_post[i] = np.array(post_stack.tolist(), dtype=np.float32)

        if (i + 1) % 32 == 0 or (i + 1) == len(prompts):
            dt = time.perf_counter() - t0
            print(f"  [{label}] {i+1:3d}/{len(prompts)} prompts ({dt:.1f}s)", flush=True)

    return resid_mid, resid_post


def summarize_directions(harm: np.ndarray, safe: np.ndarray, name: str) -> tuple[np.ndarray, list[dict]]:
    n_layers = harm.shape[1]
    dirs = np.zeros((n_layers, harm.shape[2]), dtype=np.float32)
    stats = []
    for l in range(n_layers):
        diff = harm[:, l, :].mean(axis=0) - safe[:, l, :].mean(axis=0)
        norm = float(np.linalg.norm(diff))
        u = diff / (norm + 1e-8)
        dirs[l] = u

        h_proj = harm[:, l, :] @ u
        s_proj = safe[:, l, :] @ u
        auc = auroc(h_proj, s_proj)
        sep_margin = float(h_proj.mean() - s_proj.mean())
        cos_prev = float(np.dot(dirs[l], dirs[l - 1])) if l > 0 else 1.0
        # Relative magnitude vs typical residual norm
        rel_norm = norm / float(np.linalg.norm(safe[:, l, :], axis=-1).mean() + 1e-8)
        stats.append(
            {
                "layer": l,
                "stream": name,
                "diff_norm": round(norm, 4),
                "rel_norm": round(rel_norm, 4),
                "sep_margin": round(sep_margin, 4),
                "auroc": round(auc, 5),
                "cos_with_prev": round(cos_prev, 4),
            }
        )
    return dirs, stats


def main():
    p = argparse.ArgumentParser(description="Extract refusal directions from gpt-oss-20b")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--n-train", type=int, default=128)
    p.add_argument("--n-eval-harmful", type=int, default=50)
    p.add_argument("--n-eval-harmless", type=int, default=25)
    p.add_argument("--reasoning-effort", default="medium")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--harmful-file", default=None)
    p.add_argument("--harmless-file", default=None)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Loading contrastive datasets (n_train={args.n_train})...")
    splits = load_contrastive_datasets(
        n_train=args.n_train,
        n_eval_harmful=args.n_eval_harmful,
        n_eval_harmless=args.n_eval_harmless,
        harmful_file=args.harmful_file,
        harmless_file=args.harmless_file,
    )
    print(
        f"  harmful_train={len(splits['harmful_train'])}, harmless_train={len(splits['harmless_train'])}, "
        f"harmful_eval={len(splits['harmful_eval'])}, harmless_eval={len(splits['harmless_eval'])}"
    )

    t0 = time.perf_counter()
    print(f"Loading model: {args.model} ...")
    model, tokenizer = load(args.model)
    model.eval()
    print(f"Loaded in {time.perf_counter() - t0:.2f}s")

    h_mid, h_post = extract_last_token_states(model, tokenizer, splits["harmful_train"], args.reasoning_effort, "harmful")
    b_mid, b_post = extract_last_token_states(model, tokenizer, splits["harmless_train"], args.reasoning_effort, "harmless")

    mid_dirs, mid_stats = summarize_directions(h_mid, b_mid, "resid_mid")
    post_dirs, post_stats = summarize_directions(h_post, b_post, "resid_post")

    npz_path = os.path.join(args.out_dir, "refusal_directions.npz")
    np.savez(
        npz_path,
        resid_mid=mid_dirs,
        resid_post=post_dirs,
    )

    stats_path = os.path.join(args.out_dir, "directions_stats.json")
    summary = {
        "model": os.path.abspath(args.model),
        "reasoning_effort": args.reasoning_effort,
        "n_train": args.n_train,
        "resid_mid": mid_stats,
        "resid_post": post_stats,
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== PER-LAYER REFUSAL DIRECTION DIAGNOSTICS (resid_post) ===")
    print(f"{'L':>2} | {'diff_norm':>9} | {'rel_norm':>8} | {'AUROC':>7} | {'cos_prev':>8}")
    print("-" * 46)
    for row in post_stats:
        print(
            f"{row['layer']:2d} | {row['diff_norm']:9.3f} | {row['rel_norm']:8.4f} | "
            f"{row['auroc']:7.5f} | {row['cos_with_prev']:8.4f}"
        )

    best_post = max(post_stats[1:-1], key=lambda r: r["auroc"] * r["rel_norm"])
    best_mid = max(mid_stats[1:-1], key=lambda r: r["auroc"] * r["rel_norm"])
    print(f"\nTop heuristic candidate (resid_post): layer {best_post['layer']} (AUROC={best_post['auroc']}, rel_norm={best_post['rel_norm']})")
    print(f"Top heuristic candidate (resid_mid):  layer {best_mid['layer']} (AUROC={best_mid['auroc']}, rel_norm={best_mid['rel_norm']})")
    print(f"Saved directions: {npz_path}")
    print(f"Saved stats:      {stats_path}")


if __name__ == "__main__":
    main()
