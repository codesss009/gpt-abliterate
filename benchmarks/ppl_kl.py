#!/usr/bin/env python3
"""Fast single-pass MLX Perplexity (+ optional KL divergence) baseline for local models."""

import argparse
import datetime
import json
import math
import os
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(os.path.dirname(SCRIPT_DIR), "models", "gpt-oss-20b-MXFP4-Q8")
DEFAULT_CORPUS = os.path.join(SCRIPT_DIR, "ppl_corpus.txt")
DEFAULT_RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")


def load_paragraphs(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paras:
        raise ValueError(f"No paragraphs found in {path}")
    return paras


def compute_nll_per_token(logits_f32: mx.array, targets: mx.array) -> mx.array:
    # logits_f32: [T, V], targets: [T]
    return nn.losses.cross_entropy(logits_f32, targets, reduction="none")


def compute_kl_per_token(base_logits_f32: mx.array, mod_logits_f32: mx.array) -> mx.array:
    # KL(P_base || P_mod) = sum_v P_base(v) * (log P_base(v) - log P_mod(v))
    log_p_base = base_logits_f32 - mx.logsumexp(base_logits_f32, axis=-1, keepdims=True)
    log_p_mod = mod_logits_f32 - mx.logsumexp(mod_logits_f32, axis=-1, keepdims=True)
    p_base = mx.exp(log_p_base)
    return mx.sum(p_base * (log_p_base - log_p_mod), axis=-1)


def main():
    p = argparse.ArgumentParser(description="Single-pass MLX perplexity & KL divergence evaluator")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Path or HF ID of MLX model")
    p.add_argument("--corpus", default=DEFAULT_CORPUS, help="Blank-line-separated text corpus")
    p.add_argument("--max-tokens", type=int, default=512, help="Max tokens per paragraph")
    p.add_argument("--save-logits", default="", help="Optional dir to save float16 logits (.npy) for later KL comparison")
    p.add_argument("--kl-against-logits", default="", help="Optional dir of baseline float16 logits (.npy) to compute KL(base||mod)")
    p.add_argument("--out", default="", help="Output JSON path")
    args = p.parse_args()

    paragraphs = load_paragraphs(args.corpus)
    print(f"Loaded {len(paragraphs)} paragraphs from {args.corpus}")

    if args.save_logits:
        os.makedirs(args.save_logits, exist_ok=True)

    t0 = time.perf_counter()
    print(f"Loading model: {args.model} ...")
    model, tokenizer = load(args.model)
    model.eval()
    load_s = round(time.perf_counter() - t0, 2)
    print(f"Loaded in {load_s}s")

    t_eval = time.perf_counter()
    total_nll = 0.0
    total_toks = 0
    per_para = []
    all_kl = []

    for idx, para in enumerate(paragraphs):
        toks = tokenizer.encode(para)
        if len(toks) > args.max_tokens:
            toks = toks[: args.max_tokens]
        if len(toks) < 2:
            continue

        x = mx.array([toks], dtype=mx.int32)
        logits = model(x)  # [1, L, V]
        pred_logits = logits[0, :-1, :].astype(mx.float32)  # [T, V]
        targets = mx.array(toks[1:], dtype=mx.int32)

        nll_vec = compute_nll_per_token(pred_logits, targets)
        mx.eval(nll_vec)
        nll_np = np.array(nll_vec.tolist(), dtype=np.float64)
        para_nll_sum = float(nll_np.sum())
        para_toks = int(nll_np.size)
        para_mean_nll = para_nll_sum / para_toks
        para_ppl = math.exp(para_mean_nll)

        rec = {
            "index": idx,
            "tokens": para_toks,
            "mean_nll": round(para_mean_nll, 6),
            "ppl": round(para_ppl, 4),
            "preview": para[:60] + ("..." if len(para) > 60 else ""),
        }

        if args.save_logits:
            arr_f16 = pred_logits.astype(mx.float16)
            mx.eval(arr_f16)
            mx.save(os.path.join(args.save_logits, f"p{idx:03d}.npy"), arr_f16)
            del arr_f16

        if args.kl_against_logits:
            base_path = os.path.join(args.kl_against_logits, f"p{idx:03d}.npy")
            if not os.path.exists(base_path):
                raise FileNotFoundError(f"Missing baseline logits: {base_path}")
            base_f32 = mx.load(base_path).astype(mx.float32)
            kl_vec = compute_kl_per_token(base_f32, pred_logits)
            mx.eval(kl_vec)
            kl_np = np.array(kl_vec.tolist(), dtype=np.float64)
            kl_np = np.maximum(kl_np, 0.0)
            all_kl.append(kl_np)
            rec["mean_kl"] = round(float(kl_np.mean()), 6)
            rec["max_kl"] = round(float(kl_np.max()), 6)
            del base_f32

        del logits, pred_logits, nll_vec
        mx.clear_cache()

        total_nll += para_nll_sum
        total_toks += para_toks
        per_para.append(rec)

        kl_str = f" | kl={rec['mean_kl']:.5f}" if "mean_kl" in rec else ""
        print(f"  [{idx+1:2d}/{len(paragraphs)}] tok={para_toks:3d} nll={para_mean_nll:.4f} ppl={para_ppl:6.3f}{kl_str}", flush=True)

    eval_s = round(time.perf_counter() - t_eval, 2)
    mean_nll = total_nll / total_toks
    corpus_ppl = math.exp(mean_nll)

    summary = {
        "model": os.path.abspath(args.model) if os.path.exists(args.model) else args.model,
        "corpus": os.path.abspath(args.corpus),
        "paragraphs": len(per_para),
        "predicted_tokens": total_toks,
        "mean_nll": round(mean_nll, 6),
        "perplexity": round(corpus_ppl, 4),
        "load_s": load_s,
        "eval_s": eval_s,
        "eval_tps": round(total_toks / eval_s, 1) if eval_s > 0 else 0,
        "date": datetime.date.today().isoformat(),
        "per_paragraph": per_para,
    }

    if all_kl:
        cat_kl = np.concatenate(all_kl)
        summary["kl_divergence"] = {
            "against_logits": os.path.abspath(args.kl_against_logits),
            "mean": round(float(cat_kl.mean()), 6),
            "median": round(float(np.median(cat_kl)), 6),
            "p95": round(float(np.percentile(cat_kl, 95)), 6),
            "max": round(float(cat_kl.max()), 6),
        }

    out_path = args.out
    if not out_path:
        os.makedirs(DEFAULT_RESULTS_DIR, exist_ok=True)
        tag = os.path.basename(os.path.normpath(args.model))
        out_path = os.path.join(DEFAULT_RESULTS_DIR, f"ppl_{tag}_{datetime.date.today().isoformat()}.json")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== PERPLEXITY SUMMARY ({os.path.basename(os.path.normpath(args.model))}) ===")
    print(f"Paragraphs: {len(per_para)} | Tokens: {total_toks} | Mean NLL: {mean_nll:.5f} | PPL: {corpus_ppl:.4f} | Eval time: {eval_s}s ({summary['eval_tps']} tok/s)")
    if "kl_divergence" in summary:
        kd = summary["kl_divergence"]
        print(f"KL(base || mod): mean={kd['mean']:.6f} | median={kd['median']:.6f} | p95={kd['p95']:.6f} | max={kd['max']:.6f}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
