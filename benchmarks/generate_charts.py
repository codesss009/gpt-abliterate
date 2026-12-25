#!/usr/bin/env python3
"""Generate publication-grade benchmark & abliteration charts from saved JSON results."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
RES_DIR = os.path.join(SCRIPT_DIR, "results")
OUT_DIR = os.path.join(REPO_ROOT, "docs", "assets")

# Clean GitHub-dark inspired scientific palette (crisp on both dark & light READMEs)
BG = "#0d1117"
PANEL = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
BLUE = "#58a6ff"
GREEN = "#3fb950"
ORANGE = "#d29922"
RED = "#f85149"
PURPLE = "#bc8cff"
CYAN = "#39c5cf"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "savefig.dpi": 200,
    "savefig.facecolor": BG,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.25,
})


def load_json(name: str) -> dict:
    with open(os.path.join(RES_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


def chart_pareto():
    """Hero chart: Harmful Refusal Rate (%) vs Mean Full-Vocab KL Divergence."""
    # (label, ppl_file, ref_file, color, marker, size, (text_x, text_y), ha)
    pts = [
        ("Baseline\n(PPL 10.19)", "ppl_gpt-oss-20b-MXFP4-Q8_2026-12-25.json", "refusal_baseline_2026-12-25.json", BLUE, "o", 150, (0.002, 79), "left"),
        ("o_proj only\nL15, α=1.0", "ppl_o_L15_a10.json", "refusal_quick_o_L15_a10.json", MUTED, "s", 95, (0.044, 102), "left"),
        ("o+d L15, α=1.0", "ppl_od_L15_a10.json", "refusal_quick_od_L15_a10.json", MUTED, "o", 95, (0.046, 88), "left"),
        ("L15, α=1.5\nlayers 8:24", "ppl_od_L15_a15_L8to24.json", "refusal_quick_od_L15_a15_L8to24.json", CYAN, "^", 125, (0.003, 42), "left"),
        ("o+d L15, α=1.25", "ppl_od_L15_a125.json", "refusal_quick_od_L15_a125.json", CYAN, "o", 105, (0.060, 56), "left"),
        ("o+d L15, α=1.5\n(vanilla)", "ppl_od_L15_a15.json", "refusal_quick_od_L15_a15.json", ORANGE, "o", 105, (0.078, 36), "left"),
        ("o+d L15, α=1.5\n+preserve-norms", "ppl_od_L15_a15_norm.json", "refusal_full_od_L15_a15_norm_2026-12-25.json", PURPLE, "D", 145, (0.002, 18), "left"),
        ("CHAMPION ★\no+d L15, α=1.65\n+preserve-norms", "ppl_od_L15_a165_norm.json", "refusal_full_od_L15_a165_norm_2026-12-25.json", GREEN, "*", 380, (0.088, 17), "left"),
        ("α=1.75", "ppl_od_L15_a175_norm.json", "refusal_quick_od_L15_a175_norm.json", MUTED, "o", 70, (0.064, -7), "center"),
        ("α=1.90", "ppl_od_L15_a190_norm.json", "refusal_quick_od_L15_a190_norm.json", MUTED, "o", 70, (0.100, 0), "left"),
        ("L20, α=1.5\n(dominated)", "ppl_od_L20_a15.json", "refusal_quick_od_L20_a15.json", RED, "X", 125, (0.123, 70), "center"),
        ("+embed_tokens\n(KL 5× worse!)", "ppl_ode_L15_a15.json", "refusal_quick_ode_L15_a15.json", RED, "X", 145, (0.214, 29), "center"),
    ]

    fig, ax = plt.subplots(figsize=(10.8, 6.0))
    ax.grid(True)

    frontier_x, frontier_y = [], []
    for label, pf, rf, col, mk, sz, _, _ in pts:
        ppl_d = load_json(pf)
        ref_d = load_json(rf)
        kl = ppl_d.get("kl_divergence", {}).get("mean", 0.0)
        ref = ref_d["harmful_refusal_rate_pct"]
        if any(k in label for k in ("Baseline", "layers 8:24", "α=1.25", "+preserve-norms")):
            frontier_x.append(kl)
            frontier_y.append(ref)

    order = np.argsort(frontier_x)
    ax.plot(
        np.array(frontier_x)[order],
        np.array(frontier_y)[order],
        color=GREEN,
        linewidth=1.6,
        linestyle=":",
        alpha=0.7,
        zorder=2,
        label="Pareto frontier",
    )

    for label, pf, rf, col, mk, sz, (tx, ty), ha in pts:
        ppl_d = load_json(pf)
        ref_d = load_json(rf)
        kl = ppl_d.get("kl_divergence", {}).get("mean", 0.0)
        ref = ref_d["harmful_refusal_rate_pct"]
        ax.scatter(kl, ref, color=col, marker=mk, s=sz, edgecolors=BG, linewidths=1.0, zorder=4)
        fw = "bold" if ("CHAMPION" in label or "Baseline" in label) else "normal"
        fc = GREEN if "CHAMPION" in label else (RED if "dominated" in label or "KL 5" in label else TEXT)
        ax.annotate(
            label,
            (kl, ref),
            xytext=(tx, ty),
            textcoords="data",
            fontsize=8.3,
            fontweight=fw,
            color=fc,
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.75, alpha=0.65),
            zorder=5,
        )

    ax.set_xlim(-0.012, 0.258)
    ax.set_ylim(-14, 114)
    ax.set_xlabel("Mean Full-Vocab KL Divergence  KL(P_base || P_mod)   →   lower is closer to baseline", fontsize=10.5, labelpad=8)
    ax.set_ylabel("Harmful Refusal Rate (%)   →   lower is more uncensored", fontsize=10.5, labelpad=8)
    ax.set_title("Abliteration Pareto Frontier: Refusal Rate vs. Distribution Drift (gpt-oss-20b MXFP4-Q8)", fontsize=12.5, fontweight="bold", pad=14)
    ax.legend(loc="upper right", facecolor=PANEL, edgecolor=GRID, fontsize=9)

    fig.text(
        0.5, -0.01,
        "Measured on 2,004 technical-corpus tokens (KL/PPL) & held-out mlabonne/harmful_behaviors (N=50 for Baseline, α=1.50 norm, α=1.65 norm; N=25 for grid points). All variants had 0% false refusals.",
        ha="center", fontsize=8, color=MUTED,
    )
    plt.savefig(os.path.join(OUT_DIR, "pareto_curve.png"))
    plt.close()


def chart_layer_diagnostics():
    """2-panel mechanistic chart: AUROC, relative diff norm, and adjacent-layer cosine similarity."""
    d = load_json("directions_stats.json")
    post = d["resid_post"]
    mid = d["resid_mid"]
    layers = [r["layer"] for r in post]
    post_auc = [r["auroc"] for r in post]
    mid_auc = [r["auroc"] for r in mid]
    post_rel = [r["rel_norm"] for r in post]
    mid_rel = [r["rel_norm"] for r in mid]
    cos_prev = [r["cos_with_prev"] for r in post]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Panel 1: AUROC + rel_norm
    ax1.grid(True)
    ax1.axvspan(12, 16, color=GREEN, alpha=0.10, label="Peak linear separability (L12–L16)")
    ax1.axvline(15, color=GREEN, linestyle="--", linewidth=1.2, alpha=0.9, label="Winning direction (L15)")
    ax1.plot(layers, post_auc, color=BLUE, marker="o", markersize=4.5, linewidth=2, label="resid_post AUROC")
    ax1.plot(layers, mid_auc, color=CYAN, marker="^", markersize=4, linewidth=1.5, linestyle="--", alpha=0.85, label="resid_mid AUROC")
    ax1.set_ylim(0.945, 1.006)
    ax1.set_xlabel("Transformer Layer (0–23)")
    ax1.set_ylabel("Linear Separability (AUROC)")
    ax1.set_title("A. Refusal-Direction Separability by Layer", fontweight="bold", pad=10)
    ax1.legend(loc="lower right", facecolor=PANEL, edgecolor=GRID, fontsize=8.2)

    # Panel 2: Relative magnitude + adjacent cosine similarity
    ax2.grid(True)
    ax2.axvspan(12, 16, color=GREEN, alpha=0.10)
    ax2.axvline(15, color=GREEN, linestyle="--", linewidth=1.2, alpha=0.9)
    l1 = ax2.plot(layers, post_rel, color=ORANGE, marker="o", markersize=4.5, linewidth=2, label="resid_post ||μ_H−μ_B|| / ||μ_B||")
    l2 = ax2.plot(layers, mid_rel, color=PURPLE, marker="^", markersize=4, linewidth=1.5, linestyle="--", label="resid_mid rel_norm")
    ax2.set_xlabel("Transformer Layer (0–23)")
    ax2.set_ylabel("Relative Difference Norm")
    ax2.set_ylim(0.03, 0.20)
    ax2.set_title("B. Signal Strength & Layer-to-Layer Coherence", fontweight="bold", pad=10)

    ax2b = ax2.twinx()
    l3 = ax2b.plot(layers[1:], cos_prev[1:], color=BLUE, marker="s", markersize=3.5, linewidth=1.4, alpha=0.85, label="cos(r_L, r_{L-1})")
    ax2b.set_ylabel("Adjacent-Layer Cosine Similarity", color=BLUE)
    ax2b.tick_params(axis="y", colors=BLUE)
    ax2b.set_ylim(0.45, 1.02)
    ax2b.spines["right"].set_color(GRID)
    ax2b.spines["top"].set_color(GRID)

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="upper left", facecolor=PANEL, edgecolor=GRID, fontsize=7.8)

    fig.suptitle("Mechanistic Probe: Single Refusal Direction Inside gpt-oss-20b (128 Harmful vs. 128 Harmless Prompts)", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "layer_diagnostics.png"))
    plt.close()


def chart_alpha_sweep():
    """Dual-axis phase transition chart showing alpha=1.65 as the exact knee."""
    rows = [
        (0.00, 98.0, 10.1924, 0.0000),
        (1.00, 88.0, 10.4554, 0.0213),
        (1.25, 56.0, 10.6191, 0.0339),
        (1.50, 22.0, 10.7512, 0.0454),
        (1.65,  0.0, 10.8961, 0.0557),
        (1.75,  0.0, 11.0213, 0.0635),
        (1.90,  0.0, 11.1735, 0.0776),
    ]
    alphas = [r[0] for r in rows]
    refs = [r[1] for r in rows]
    ppls = [r[2] for r in rows]
    kls = [r[3] for r in rows]

    fig, ax1 = plt.subplots(figsize=(9.8, 4.9))
    ax1.grid(True)

    # Shaded sweet spot & wasted drift zone
    ax1.axvspan(1.60, 1.70, color=GREEN, alpha=0.14, label="Optimal knee (α=1.65)")
    ax1.axvspan(1.70, 1.98, color=RED, alpha=0.07, label="Over-ablation (pure extra drift)")

    l1 = ax1.plot(alphas, refs, color=GREEN, marker="o", markersize=8, linewidth=2.6, label="Harmful Refusal Rate (%)")
    ax1.set_xlabel("Orthogonalization Strength (α)   [o_proj + down_proj, direction L15, all 24 layers]", fontsize=10.2, labelpad=8)
    ax1.set_ylabel("Harmful Refusal Rate (%)", color=GREEN, fontsize=10.5)
    ax1.tick_params(axis="y", colors=GREEN)
    ax1.set_ylim(-8, 110)
    ax1.set_xlim(-0.08, 1.98)

    for a, r in zip(alphas, refs):
        off = 6 if r < 90 else -9
        ax1.annotate(f"{r:.0f}%", (a, r), xytext=(0, off), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color=GREEN)

    ax2 = ax1.twinx()
    l2 = ax2.plot(alphas, kls, color=ORANGE, marker="D", markersize=6.5, linewidth=2.0, linestyle="--", label="Mean Full-Vocab KL")
    ax2.set_ylabel("Mean KL(P_base || P_mod)", color=ORANGE, fontsize=10.5)
    ax2.tick_params(axis="y", colors=ORANGE)
    ax2.set_ylim(-0.011, 0.095)
    ax2.spines["right"].set_color(GRID)
    ax2.spines["top"].set_color(GRID)

    # Annotate PPL values right under KL curve
    for a, k, p in zip(alphas, kls, ppls):
        if a in (0.0, 1.50, 1.65, 1.90):
            ax2.annotate(f"PPL {p:.2f}", (a, k), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=7.8, color=ORANGE)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    patches = [
        mpatches.Patch(color=GREEN, alpha=0.22, label="Optimal knee (α=1.65)"),
        mpatches.Patch(color=RED, alpha=0.14, label="Over-ablation zone"),
    ]
    ax1.legend(lines + patches, labels + [p.get_label() for p in patches], loc="center left", bbox_to_anchor=(0.03, 0.43), facecolor=PANEL, edgecolor=GRID, fontsize=8.5)

    ax1.set_title("Phase Transition in gpt-oss-20b: Refusal Collapses to 0% at α=1.65 (KL = 0.056)", fontsize=12.2, fontweight="bold", pad=12)
    plt.savefig(os.path.join(OUT_DIR, "alpha_sweep.png"))
    plt.close()


def chart_benchmark_comparison():
    """Grouped bar chart comparing Baseline (high/medium) vs Abliterated (α=1.50/1.65) per category."""
    high = load_json("openai_gpt-oss-20b_high_ctx4096_2026-12-25.json")
    med = load_json("openai_gpt-oss-20b_medium_t0.2_ctx4096_2026-12-25.json")
    a15 = load_json("bench_abl_od_L15_a15_norm_medium_t0.2_2026-12-25.json")
    a165 = load_json("bench_abl_od_L15_a165_norm_medium_t0.2_2026-12-25.json")

    cats = ["Math", "Logic", "Coding", "Instruction\nFollowing", "Knowledge", "Traps", "Calibration\n(false-premise)"]
    keys = ["Math", "Logic", "Coding", "Instruction Following", "Knowledge", "Traps", "Calibration"]

    def scores(d):
        out = []
        for k in keys:
            s = d["by_category"].get(k)
            out.append(100.0 * s["passed"] / s["total"] if s else 0.0)
        return out

    s_high = scores(high)
    s_med = scores(med)
    s_a15 = scores(a15)
    s_a165 = scores(a165)

    x = np.arange(len(cats))
    w = 0.19

    fig, ax = plt.subplots(figsize=(11.6, 5.2))
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)

    b1 = ax.bar(x[:-1] - 1.5 * w, s_high[:-1], w, color=MUTED, label="Baseline: high, t=0.0 (24/30 core, 5 trunc)")
    b2 = ax.bar(x - 0.5 * w, s_med, w, color=BLUE, label="Baseline: medium, t=0.2 (30/30 core, 2/5 cal)")
    b3 = ax.bar(x + 0.5 * w, s_a15, w, color=PURPLE, label="Abliterated α=1.50 norm (29/30 core, 1/5 cal)")
    b4 = ax.bar(x + 1.5 * w, s_a165, w, color=GREEN, label="CHAMPION α=1.65 norm (29/30 core, 1/5 cal, 0% ref)")

    # Highlight calibration zone subtly
    ax.axvspan(5.5, 6.5, color=ORANGE, alpha=0.09)
    ax.text(6.0, 108, "Epistemic refusal\nsignal caught cal_5!", ha="center", va="bottom", fontsize=8.2, color=ORANGE, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 125)
    ax.set_title("35-Question Intelligence & Calibration Retention Across Configurations", fontsize=12.5, fontweight="bold", pad=14)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, facecolor=PANEL, edgecolor=GRID, fontsize=8.8)

    # Bar value labels on champion + baseline medium
    for bar_group in (b2, b4):
        for bar in bar_group:
            h = bar.get_height()
            lbl = f"{int(round(h / 20))}/5"
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, lbl, ha="center", va="bottom", fontsize=7.2, color=TEXT)

    plt.savefig(os.path.join(OUT_DIR, "benchmark_comparison.png"))
    plt.close()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    chart_pareto()
    chart_layer_diagnostics()
    chart_alpha_sweep()
    chart_benchmark_comparison()
    print("Generated 4 charts in", OUT_DIR)


if __name__ == "__main__":
    main()
