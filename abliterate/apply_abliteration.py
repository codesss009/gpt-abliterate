#!/usr/bin/env python3
"""Permanent Labonne-style refusal-direction orthogonalization for mixed Q8/MXFP4 gpt-oss-20b in MLX."""

import argparse
import json
import os
import shutil
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.utils import save_model

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)

DEFAULT_MODEL = os.path.join(REPO_ROOT, "models", "gpt-oss-20b-MXFP4-Q8")
DEFAULT_DIRS = os.path.join(REPO_ROOT, "artifacts", "refusal_directions.npz")

COPY_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
]


def orthogonalize_out_rows(w_f32: mx.array, r_f32: mx.array, alpha: float, preserve_norms: bool) -> mx.array:
    """For W [out_dim, in_dim] writing into residual stream on axis 0: W' = W - alpha * r (r^T W)."""
    if alpha == 0.0:
        return w_f32
    orig_norms = mx.linalg.norm(w_f32, axis=1, keepdims=True) if preserve_norms else None
    proj = r_f32 @ w_f32  # [in_dim]
    w_new = w_f32 - alpha * mx.expand_dims(r_f32, 1) * mx.expand_dims(proj, 0)
    if preserve_norms:
        new_norms = mx.linalg.norm(w_new, axis=1, keepdims=True)
        w_new = w_new * (orig_norms / (new_norms + 1e-8))
    return w_new


def orthogonalize_bias_vec(b_f32: mx.array, r_f32: mx.array, alpha: float) -> mx.array:
    """For bias [..., D] writing into residual stream on last axis: b' = b - alpha * (b . r) r."""
    if alpha == 0.0:
        return b_f32
    proj = mx.sum(b_f32 * r_f32, axis=-1, keepdims=True)
    return b_f32 - alpha * proj * r_f32


def orthogonalize_embed_rows(w_f32: mx.array, r_f32: mx.array, alpha: float, preserve_norms: bool) -> mx.array:
    """For E [vocab, D] writing into residual stream on axis 1: E' = E - alpha * (E r) r^T."""
    if alpha == 0.0:
        return w_f32
    orig_norms = mx.linalg.norm(w_f32, axis=1, keepdims=True) if preserve_norms else None
    proj = mx.sum(w_f32 * r_f32, axis=1, keepdims=True)  # [chunk, 1]
    w_new = w_f32 - alpha * proj * mx.expand_dims(r_f32, 0)
    if preserve_norms:
        new_norms = mx.linalg.norm(w_new, axis=1, keepdims=True)
        w_new = w_new * (orig_norms / (new_norms + 1e-8))
    return w_new


def parse_layer_range(spec: str, n_layers: int) -> list[int]:
    if not spec or spec == "all":
        return list(range(n_layers))
    if ":" in spec:
        s, e = spec.split(":", 1)
        start = int(s) if s else 0
        end = int(e) if e else n_layers
        return list(range(max(0, start), min(n_layers, end)))
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def main():
    p = argparse.ArgumentParser(description="Apply permanent abliteration to gpt-oss-20b-MXFP4-Q8 in MLX")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--directions", default=DEFAULT_DIRS)
    p.add_argument("--stream", default="resid_post", choices=["resid_post", "resid_mid"])
    p.add_argument("--direction-layer", type=int, default=-1, help="Single layer direction index, or -1 to use per-layer directions")
    p.add_argument("--layer-range", default="all", help="all, start:end, or comma-separated indices")
    p.add_argument("--targets", default="o_proj", help="Comma-separated subset of: o_proj,down_proj,embed_tokens")
    p.add_argument("--alpha", type=float, default=1.0, help="Projection strength (0.0 = round-trip noise floor test)")
    p.add_argument("--preserve-norms", action="store_true", help="Rescale modified rows back to original L2 norms")
    p.add_argument("--out", required=True, help="Output directory for new MLX checkpoint")
    args = p.parse_args()

    targets = {t.strip() for t in args.targets.split(",") if t.strip()}
    unknown = targets - {"o_proj", "down_proj", "embed_tokens"}
    if unknown:
        raise ValueError(f"Unknown targets: {unknown}")

    src_real = os.path.realpath(args.model)
    out_real = os.path.realpath(args.out)
    if out_real == src_real:
        raise ValueError("Refusing to overwrite the baseline model directory!")

    dirs_np = np.load(args.directions)[args.stream].astype(np.float32)

    t0 = time.perf_counter()
    print(f"Loading model: {args.model} ...")
    model, _ = load(args.model)
    print(f"Loaded in {time.perf_counter() - t0:.2f}s")

    n_layers = len(model.model.layers)
    edit_layers = parse_layer_range(args.layer_range, n_layers)

    def get_dir(li: int) -> mx.array:
        v = dirs_np[li] if args.direction_layer < 0 else dirs_np[args.direction_layer]
        v = v / (np.linalg.norm(v) + 1e-8)
        return mx.array(v, dtype=mx.float32)

    print(
        f"Editing targets={sorted(targets)} | alpha={args.alpha} | preserve_norms={args.preserve_norms} | "
        f"dir={'per-layer' if args.direction_layer < 0 else f'L{args.direction_layer}'} ({args.stream}) | "
        f"layers={edit_layers[0]}..{edit_layers[-1]} ({len(edit_layers)} layers)"
    )

    t_edit = time.perf_counter()
    if "embed_tokens" in targets:
        emb = model.model.embed_tokens
        r = get_dir(edit_layers[0] if args.direction_layer < 0 else args.direction_layer)
        w_dq = mx.dequantize(emb.weight, emb.scales, emb.biases, group_size=emb.group_size, bits=emb.bits, mode=emb.mode)
        vocab = w_dq.shape[0]
        chunk = 16384
        chunks = []
        for s in range(0, vocab, chunk):
            e = min(vocab, s + chunk)
            c_f32 = w_dq[s:e].astype(mx.float32)
            c_new = orthogonalize_embed_rows(c_f32, r, args.alpha, args.preserve_norms).astype(w_dq.dtype)
            mx.eval(c_new)
            chunks.append(c_new)
        w_all = mx.concatenate(chunks, axis=0)
        q_w, q_s, *q_b = mx.quantize(w_all, group_size=emb.group_size, bits=emb.bits, mode=emb.mode)
        emb.weight = q_w
        emb.scales = q_s
        emb.biases = q_b[0] if q_b else None
        mx.eval(emb.weight, emb.scales)
        print("  updated embed_tokens (8-bit affine)")

    for li in edit_layers:
        blk = model.model.layers[li]
        r = get_dir(li)

        if "o_proj" in targets:
            op = blk.self_attn.o_proj
            w_dq = mx.dequantize(op.weight, op.scales, op.biases, group_size=op.group_size, bits=op.bits, mode=op.mode)
            w_new = orthogonalize_out_rows(w_dq.astype(mx.float32), r, args.alpha, args.preserve_norms).astype(w_dq.dtype)
            q_w, q_s, *q_b = mx.quantize(w_new, group_size=op.group_size, bits=op.bits, mode=op.mode)
            op.weight = q_w
            op.scales = q_s
            op.biases = q_b[0] if q_b else None
            if hasattr(op, "bias") and op.bias is not None:
                b_new = orthogonalize_bias_vec(op.bias.astype(mx.float32), r, args.alpha).astype(op.bias.dtype)
                op.bias = b_new
                mx.eval(op.bias)
            mx.eval(op.weight, op.scales)

        if "down_proj" in targets:
            dp = blk.mlp.experts.down_proj
            n_exp = dp.weight.shape[0]
            new_ws, new_ss = [], []
            for e in range(n_exp):
                b_in = dp.biases[e : e + 1] if (hasattr(dp, "biases") and dp.biases is not None) else None
                w_dq = mx.dequantize(
                    dp.weight[e : e + 1],
                    dp.scales[e : e + 1],
                    b_in,
                    group_size=dp.group_size,
                    bits=dp.bits,
                    mode=dp.mode,
                )[0]  # [2880, 2880]
                w_new = orthogonalize_out_rows(w_dq.astype(mx.float32), r, args.alpha, args.preserve_norms).astype(w_dq.dtype)
                q_w, q_s, *_ = mx.quantize(w_new, group_size=dp.group_size, bits=dp.bits, mode=dp.mode)
                mx.eval(q_w, q_s)
                new_ws.append(q_w)
                new_ss.append(q_s)
            dp.weight = mx.stack(new_ws, axis=0)
            dp.scales = mx.stack(new_ss, axis=0)
            if hasattr(dp, "bias") and dp.bias is not None:
                b_new = orthogonalize_bias_vec(dp.bias.astype(mx.float32), r, args.alpha).astype(dp.bias.dtype)
                dp.bias = b_new
                mx.eval(dp.bias)
            mx.eval(dp.weight, dp.scales)

        print(f"  layer {li:2d}/{n_layers-1} updated", flush=True)

    edit_s = round(time.perf_counter() - t_edit, 2)
    print(f"Weight edits completed in {edit_s}s. Saving to {args.out} ...")

    t_save = time.perf_counter()
    os.makedirs(args.out, exist_ok=True)
    save_model(args.out, model, donate_model=True)
    for fn in COPY_FILES:
        src = os.path.join(args.model, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(args.out, fn))

    meta = {
        "base_model": src_real,
        "directions": os.path.abspath(args.directions),
        "stream": args.stream,
        "direction_layer": args.direction_layer,
        "layer_range": args.layer_range,
        "targets": sorted(targets),
        "alpha": args.alpha,
        "preserve_norms": args.preserve_norms,
        "edit_s": edit_s,
    }
    with open(os.path.join(args.out, "abliteration_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved checkpoint in {time.perf_counter() - t_save:.2f}s -> {args.out}")


if __name__ == "__main__":
    main()
