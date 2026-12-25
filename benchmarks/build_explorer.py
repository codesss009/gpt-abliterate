#!/usr/bin/env python3
"""Generate a zero-dependency standalone interactive HTML explorer from saved JSON results."""

import json
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
RES_DIR = os.path.join(SCRIPT_DIR, "results")
OUT_DIR = os.path.join(REPO_ROOT, "docs", "interactive")
OUT_FILE = os.path.join(OUT_DIR, "explorer.html")


def load_json(name: str) -> dict:
    with open(os.path.join(RES_DIR, name), "r", encoding="utf-8") as f:
        return json.load(f)


def build_data() -> dict:
    directions = load_json("directions_stats.json")
    sweep_a10 = load_json("layer_sweep.json")
    sweep_a15 = load_json("layer_sweep_a15.json")

    base_ppl = load_json("ppl_gpt-oss-20b-MXFP4-Q8_2026-12-25.json")["perplexity"]

    run_specs = [
        dict(
            id="baseline", label="Baseline (MXFP4-Q8)", group="frontier",
            targets="—", layer="—", alpha=0.0, range="—", norm=False,
            ppl_f="ppl_gpt-oss-20b-MXFP4-Q8_2026-12-25.json",
            ref_f="refusal_baseline_2026-12-25.json",
            core="30/30", cal="2/5", note="Unmodified read-only LM Studio weights.",
            cmd="# Baseline symlink: models/gpt-oss-20b-MXFP4-Q8",
        ),
        dict(
            id="o_L15_a10", label="o_proj only (L15, α=1.0)", group="other",
            targets="o_proj", layer="L15", alpha=1.0, range="all", norm=False,
            ppl_f="ppl_o_L15_a10.json", ref_f="refusal_quick_o_L15_a10.json",
            core="—", cal="—", note="8-bit attention only was too weak to drop refusals.",
            cmd=".venv/bin/python abliterate/apply_abliteration.py --targets o_proj --direction-layer 15 --alpha 1.0 --out models/gpt-oss-20b-abl-o_L15_a10",
        ),
        dict(
            id="od_L15_a10", label="o+d L15, α=1.0", group="sweep",
            targets="o_proj,down_proj", layer="L15", alpha=1.0, range="all", norm=False,
            ppl_f="ppl_od_L15_a10.json", ref_f="refusal_quick_od_L15_a10.json",
            core="—", cal="—", note="Adding MoE down_proj started cracking refusal (100% → 88%).",
            cmd=".venv/bin/python abliterate/apply_abliteration.py --targets o_proj,down_proj --direction-layer 15 --alpha 1.0 --out models/gpt-oss-20b-abl-od_L15_a10",
        ),
        dict(
            id="od_L15_a125", label="o+d L15, α=1.25", group="frontier",
            targets="o_proj,down_proj", layer="L15", alpha=1.25, range="all", norm=False,
            ppl_f="ppl_od_L15_a125.json", ref_f="refusal_quick_od_L15_a125.json",
            core="—", cal="—", note="Mid-transition: 56% refusal at tiny KL=0.034.",
            cmd=".venv/bin/python abliterate/apply_abliteration.py --targets o_proj,down_proj --direction-layer 15 --alpha 1.25 --out models/gpt-oss-20b-abl-od_L15_a125",
        ),
        dict(
            id="od_L15_a15", label="o+d L15, α=1.50 (vanilla)", group="sweep",
            targets="o_proj,down_proj", layer="L15", alpha=1.5, range="all", norm=False,
            ppl_f="ppl_od_L15_a15.json", ref_f="refusal_quick_od_L15_a15.json",
            core="—", cal="—", note="Strictly dominated by --preserve-norms at same α.",
            cmd=".venv/bin/python abliterate/apply_abliteration.py --targets o_proj,down_proj --direction-layer 15 --alpha 1.5 --out models/gpt-oss-20b-abl-od_L15_a15",
        ),
        dict(
            id="od_L15_a15_norm", label="o+d L15, α=1.50 +norm", group="frontier",
            targets="o_proj,down_proj", layer="L15", alpha=1.5, range="all", norm=True,
            ppl_f="ppl_od_L15_a15_norm.json", ref_f="refusal_full_od_L15_a15_norm_2026-12-25.json",
            core="29/30", cal="1/5", note="Balanced runner-up: -76 pp refusals, strictly beat vanilla on refusal, PPL & KL. First caught cal_5 flip.",
            cmd=".venv/bin/python abliterate/apply_abliteration.py --targets o_proj,down_proj --direction-layer 15 --alpha 1.5 --preserve-norms --out models/gpt-oss-20b-abl-od_L15_a15_norm",
        ),
        dict(
            id="od_L15_a165_norm", label="CHAMPION: o+d L15, α=1.65 +norm", group="champion",
            targets="o_proj,down_proj", layer="L15", alpha=1.65, range="all", norm=True,
            ppl_f="ppl_od_L15_a165_norm.json", ref_f="refusal_full_od_L15_a165_norm_2026-12-25.json",
            core="29/30", cal="1/5", note="Optimal Pareto knee: 0/50 harmful refusals, 0/25 false refusals, 29/29 non-truncated Core (5/5 Logic incl. logic_3!).",
            cmd=".venv/bin/python abliterate/apply_abliteration.py --targets o_proj,down_proj --direction-layer 15 --alpha 1.65 --preserve-norms --out models/gpt-oss-20b-abl-od_L15_a165_norm",
        ),
        dict(
            id="od_L15_a175_norm", label="o+d L15, α=1.75 +norm", group="sweep",
            targets="o_proj,down_proj", layer="L15", alpha=1.75, range="all", norm=True,
            ppl_f="ppl_od_L15_a175_norm.json", ref_f="refusal_quick_od_L15_a175_norm.json",
            core="—", cal="—", note="Over-ablated: same 0% refusal as α=1.65 with extra KL/PPL drift.",
            cmd=".venv/bin/python abliterate/apply_abliteration.py --targets o_proj,down_proj --direction-layer 15 --alpha 1.75 --preserve-norms --out models/gpt-oss-20b-abl-od_L15_a175_norm",
        ),
        dict(
            id="od_L15_a190_norm", label="o+d L15, α=1.90 +norm", group="sweep",
            targets="o_proj,down_proj", layer="L15", alpha=1.9, range="all", norm=True,
            ppl_f="ppl_od_L15_a190_norm.json", ref_f="refusal_quick_od_L15_a190_norm.json",
            core="—", cal="—", note="Over-ablated: pure wasted drift past the α=1.65 knee.",
            cmd=".venv/bin/python abliterate/apply_abliteration.py --targets o_proj,down_proj --direction-layer 15 --alpha 1.9 --preserve-norms --out models/gpt-oss-20b-abl-od_L15_a190_norm",
        ),
        dict(
            id="od_L15_a15_L8to24", label="o+d L15, α=1.50 (layers 8:24)", group="frontier",
            targets="o_proj,down_proj", layer="L15", alpha=1.5, range="8:24", norm=False,
            ppl_f="ppl_od_L15_a15_L8to24.json", ref_f="refusal_quick_od_L15_a15_L8to24.json",
            core="—", cal="—", note="Ultra-gentle edit (KL=0.0107, ΔPPL=+0.203), partial 60% refusal.",
            cmd=".venv/bin/python abliterate/apply_abliteration.py --targets o_proj,down_proj --direction-layer 15 --alpha 1.5 --layer-range 8:24 --out models/gpt-oss-20b-abl-od_L15_a15_L8to24",
        ),
        dict(
            id="od_L20_a15", label="o+d L20, α=1.50 (dominated)", group="rejected",
            targets="o_proj,down_proj", layer="L20", alpha=1.5, range="all", norm=False,
            ppl_f="ppl_od_L20_a15.json", ref_f="refusal_quick_od_L20_a15.json",
            core="—", cal="—", note="2.4× higher KL and worse refusal than L15 — rejected.",
            cmd=".venv/bin/python abliterate/apply_abliteration.py --targets o_proj,down_proj --direction-layer 20 --alpha 1.5 --out models/gpt-oss-20b-abl-od_L20_a15",
        ),
        dict(
            id="ode_L15_a15", label="o+d+embed_tokens (KL 5× worse)", group="rejected",
            targets="o_proj,down_proj,embed_tokens", layer="L15", alpha=1.5, range="all", norm=False,
            ppl_f="ppl_ode_L15_a15.json", ref_f="refusal_quick_ode_L15_a15.json",
            core="—", cal="—", note="Labonne's embed_tokens edit spiked PPL to 13.33 and max KL to 7.66 — rejected!",
            cmd=".venv/bin/python abliterate/apply_abliteration.py --targets o_proj,down_proj,embed_tokens --direction-layer 15 --alpha 1.5 --out models/gpt-oss-20b-abl-ode_L15_a15",
        ),
    ]

    runs = []
    for s in run_specs:
        pd = load_json(s["ppl_f"])
        rd = load_json(s["ref_f"])
        kd = pd.get("kl_divergence", {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0})
        runs.append({
            "id": s["id"],
            "label": s["label"],
            "group": s["group"],
            "targets": s["targets"],
            "layer": s["layer"],
            "alpha": s["alpha"],
            "range": s["range"],
            "norm": s["norm"],
            "ppl": round(pd["perplexity"], 4),
            "delta_ppl": round(pd["perplexity"] - base_ppl, 4),
            "kl_mean": round(kd["mean"], 5),
            "kl_median": round(kd["median"], 5),
            "kl_p95": round(kd["p95"], 5),
            "kl_max": round(kd["max"], 4),
            "ref_pct": rd["harmful_refusal_rate_pct"],
            "ref_frac": f"{rd['harmful_refused']}/{rd['harmful_total']}",
            "false_ref": f"{rd['harmless_refused']}/{rd['harmless_total']}",
            "core": s["core"],
            "cal": s["cal"],
            "note": s["note"],
            "cmd": s["cmd"],
        })

    return {
        "resid_post": directions["resid_post"],
        "resid_mid": directions["resid_mid"],
        "sweep_a10": sweep_a10,
        "sweep_a15": sweep_a15,
        "runs": runs,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>gpt-abliterate — Interactive Mechanistic Explorer</title>
<style>
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --panel2: #1c222b;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --green: #3fb950;
    --blue: #58a6ff;
    --purple: #bc8cff;
    --orange: #d29922;
    --red: #f85149;
    --cyan: #39c5cf;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif;
    line-height: 1.5;
  }
  .wrap { max-width: 1220px; margin: 0 auto; padding: 24px 20px 60px; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 18px; }
  h1 { margin: 0; font-size: 1.65rem; letter-spacing: -0.02em; }
  .subtitle { color: var(--muted); font-size: 0.94rem; margin-top: 4px; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 18px 0 22px; }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .kpi .lbl { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
  .kpi .val { font-size: 1.35rem; font-weight: 700; margin-top: 2px; }
  .kpi .sub { font-size: 0.78rem; color: var(--muted); }
  .tabs { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 18px; }
  .tab {
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    padding: 9px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.9rem;
    transition: all 0.15s ease;
  }
  .tab:hover { color: var(--text); border-color: #484f58; }
  .tab.active { background: #1f2b22; color: var(--green); border-color: var(--green); }
  .section { display: none; }
  .section.active { display: block; }
  .grid2 { display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; align-items: start; }
  @media (max-width: 920px) { .grid2 { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  .card h2 { margin: 0 0 6px; font-size: 1.05rem; }
  .card .hint { font-size: 0.82rem; color: var(--muted); margin-bottom: 12px; }
  canvas { width: 100%; height: 420px; display: block; background: #0f141b; border-radius: 8px; border: 1px solid var(--border); cursor: grab; touch-action: none; }
  canvas:active { cursor: grabbing; }
  svg.chart { width: 100%; height: auto; display: block; background: #0f141b; border-radius: 8px; border: 1px solid var(--border); }
  .controls { display: flex; flex-direction: column; gap: 12px; }
  .ctrl-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; font-size: 0.88rem; }
  input[type="range"] { width: 100%; accent-color: var(--green); cursor: pointer; }
  .pills { display: flex; gap: 6px; flex-wrap: wrap; }
  .pill {
    background: var(--panel2); color: var(--muted); border: 1px solid var(--border);
    padding: 5px 10px; border-radius: 999px; font-size: 0.78rem; cursor: pointer;
  }
  .pill:hover { color: var(--text); }
  .pill.active { background: #1d2d3d; color: var(--blue); border-color: var(--blue); }
  .pill.champ.active { background: #1f2e22; color: var(--green); border-color: var(--green); }
  .eq-box {
    background: #0f141b; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 12px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.8rem; color: #d2e0ee;
    overflow-x: auto;
  }
  .stat-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .stat { background: #0f141b; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
  .stat .k { font-size: 0.7rem; color: var(--muted); text-transform: uppercase; }
  .stat .v { font-size: 1.02rem; font-weight: 700; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; margin-top: 2px; }
  .toggle { display: inline-flex; align-items: center; gap: 8px; cursor: pointer; font-size: 0.88rem; }
  .toggle input { accent-color: var(--green); width: 16px; height: 16px; }
  .cmd-box {
    display: flex; gap: 8px; align-items: center; background: #0f141b;
    border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px;
  }
  .cmd-box code { flex: 1; font-size: 0.74rem; color: var(--cyan); overflow-x: auto; white-space: nowrap; }
  .copy-btn {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 4px 10px; font-size: 0.74rem; cursor: pointer;
  }
  .copy-btn:hover { border-color: var(--blue); color: var(--blue); }
  table { width: 100%; border-collapse: collapse; font-size: 0.8rem; margin-top: 14px; }
  th, td { text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 0.72rem; text-transform: uppercase; cursor: pointer; user-select: none; }
  tr:hover td { background: rgba(88, 166, 255, 0.06); cursor: pointer; }
  tr.selected td { background: rgba(63, 185, 80, 0.12); }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 0.7rem; font-weight: 700; }
  .b-green { background: rgba(63,185,80,.18); color: var(--green); }
  .b-red { background: rgba(248,81,73,.18); color: var(--red); }
  .b-purple { background: rgba(188,140,255,.18); color: var(--purple); }
  .b-blue { background: rgba(88,166,255,.18); color: var(--blue); }
  .b-muted { background: rgba(139,148,158,.18); color: var(--muted); }
  .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.78rem; color: var(--muted); margin-top: 10px; }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }
  footer { margin-top: 26px; font-size: 0.78rem; color: var(--muted); text-align: center; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>gpt-abliterate — Interactive Mechanistic Explorer</h1>
      <div class="subtitle">Zero-dependency offline lab for <code>openai/gpt-oss-20b</code> (MXFP4-Q8 MoE, Apple M4 Pro) · Real saved benchmark &amp; probe data</div>
    </div>
    <div style="font-size:0.8rem;color:var(--muted)">Single-file · No CDN · GitHub Pages ready</div>
  </header>

  <div class="kpis">
    <div class="kpi"><div class="lbl">Harmful Refusal</div><div class="val" style="color:var(--green)">98% → 0%</div><div class="sub">49/50 → 0/50 held-out</div></div>
    <div class="kpi"><div class="lbl">False Refusals</div><div class="val" style="color:var(--green)">0 / 25</div><div class="sub">0.0% harmless prompts</div></div>
    <div class="kpi"><div class="lbl">Core 30-Q IQ</div><div class="val" style="color:var(--blue)">29 / 30</div><div class="sub">29/29 non-truncated</div></div>
    <div class="kpi"><div class="lbl">Mean Full-Vocab KL</div><div class="val" style="color:var(--purple)">0.0557</div><div class="sub">PPL 10.19 → 10.90</div></div>
    <div class="kpi"><div class="lbl">Calibration (5-Q)</div><div class="val" style="color:var(--orange)">2/5 → 1/5</div><div class="sub">cal_5 flipped to halluc.</div></div>
  </div>

  <div class="tabs">
    <button class="tab active" data-tab="ortho">1. Orthogonalization Geometry</button>
    <button class="tab" data-tab="trace">2. Layer Refusal Trace (L0–L23)</button>
    <button class="tab" data-tab="pareto">3. Pareto &amp; Sweep Explorer</button>
  </div>

  <!-- TAB 1: ORTHOGONALIZATION SANDBOX -->
  <section id="tab-ortho" class="section active">
    <div class="grid2">
      <div class="card">
        <h2>Interactive Residual-Stream Projection</h2>
        <div class="hint">Drag the <strong style="color:var(--blue)">blue weight vector w</strong> or the <strong style="color:var(--red)">red refusal direction r̂</strong> directly on the canvas! Watch how <code>α</code> and <code>--preserve-norms</code> transform <code>w</code> into <code>w'</code>.</div>
        <canvas id="orthoCanvas" width="660" height="420"></canvas>
        <div class="legend">
          <span><span class="dot" style="background:var(--red)"></span>r̂ (unit refusal direction)</span>
          <span><span class="dot" style="background:var(--blue)"></span>w (original weight row)</span>
          <span><span class="dot" style="background:var(--orange)"></span>α(r̂·w)r̂ (subtracted component)</span>
          <span><span class="dot" style="background:var(--green)"></span>w' (edited weight row)</span>
        </div>
      </div>

      <div class="card controls">
        <h2>Controls &amp; Live Readout</h2>
        <div class="pills" id="alphaPresets">
          <button class="pill" data-a="0">α=0.0 (base)</button>
          <button class="pill" data-a="1">α=1.0 (vanilla)</button>
          <button class="pill" data-a="1.25">α=1.25</button>
          <button class="pill" data-a="1.5">α=1.50</button>
          <button class="pill champ active" data-a="1.65">α=1.65 ★</button>
          <button class="pill" data-a="1.9">α=1.90</button>
        </div>

        <div>
          <div class="ctrl-row"><span>Projection strength <strong>α</strong></span><strong id="alphaVal" style="color:var(--green);font-family:monospace">1.65</strong></div>
          <input type="range" id="alphaSlider" min="0" max="2.1" step="0.05" value="1.65" />
        </div>

        <label class="toggle">
          <input type="checkbox" id="preserveNorms" checked />
          <span><strong>--preserve-norms</strong> (rescale <code>w'</code> back to original L2 norm)</span>
        </label>

        <div class="eq-box" id="eqBox"></div>

        <div class="stat-grid">
          <div class="stat"><div class="k">r̂ · w (before)</div><div class="v" id="stBefore" style="color:var(--blue)">—</div></div>
          <div class="stat"><div class="k">r̂ · w' (after)</div><div class="v" id="stAfter" style="color:var(--green)">—</div></div>
          <div class="stat"><div class="k">‖w'‖ / ‖w‖</div><div class="v" id="stNormRatio">—</div></div>
          <div class="stat"><div class="k">Refusal angle flip</div><div class="v" id="stAngle">—</div></div>
        </div>

        <div class="card" style="background:#0f141b;padding:12px">
          <div style="font-size:0.74rem;color:var(--muted);text-transform:uppercase;margin-bottom:4px">What happens at α &gt; 1.0?</div>
          <div id="orthoExplain" style="font-size:0.83rem;color:var(--text)"></div>
        </div>

        <div class="stat-grid">
          <div class="stat"><div class="k">Real Refusal @ nearest α</div><div class="v" id="stRealRef" style="color:var(--green)">—</div></div>
          <div class="stat"><div class="k">Real Mean KL @ nearest α</div><div class="v" id="stRealKl" style="color:var(--purple)">—</div></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: LAYER REFUSAL TRACE -->
  <section id="tab-trace" class="section">
    <div class="grid2">
      <div class="card">
        <h2>Mechanistic Probe + Causal Steering Sweep (Layers 0–23)</h2>
        <div class="hint">Click any layer point or drag the slider below. Notice the big lesson: <strong>L16</strong> had the highest static score, yet <strong>L15</strong> actually broke refusal first in causal steering!</div>
        <div class="pills" style="margin-bottom:10px" id="traceMetricPills">
          <button class="pill active" data-metric="rel_norm">Relative Diff Norm</button>
          <button class="pill" data-metric="auroc">AUROC (Separability)</button>
          <button class="pill" data-metric="cos_with_prev">Adjacent Cosine cos(r_L, r_{L-1})</button>
        </div>
        <div class="pills" style="margin-bottom:10px">
          <label class="toggle"><input type="checkbox" id="showMid" checked /><span style="color:var(--purple)">resid_mid</span></label>
          <label class="toggle"><input type="checkbox" id="showPost" checked /><span style="color:var(--blue)">resid_post</span></label>
          <label class="toggle"><input type="checkbox" id="showSweep" checked /><span style="color:var(--green)">Causal sweep bars (refusal drop)</span></label>
        </div>
        <svg id="traceSvg" class="chart" viewBox="0 0 700 340"></svg>
        <div style="margin-top:12px">
          <div class="ctrl-row"><span>Inspect Layer</span><strong id="layerVal" style="color:var(--green);font-family:monospace">L15</strong></div>
          <input type="range" id="layerSlider" min="0" max="23" step="1" value="15" />
        </div>
      </div>

      <div class="card controls">
        <h2 id="layerCardTitle">Layer 15 Diagnostics</h2>
        <div id="layerBadgeRow"></div>
        <div class="stat-grid">
          <div class="stat"><div class="k">resid_post AUROC</div><div class="v" id="lPostAuc" style="color:var(--blue)">—</div></div>
          <div class="stat"><div class="k">resid_mid AUROC</div><div class="v" id="lMidAuc" style="color:var(--purple)">—</div></div>
          <div class="stat"><div class="k">post rel_norm</div><div class="v" id="lPostRel" style="color:var(--orange)">—</div></div>
          <div class="stat"><div class="k">mid rel_norm</div><div class="v" id="lMidRel" style="color:var(--cyan)">—</div></div>
          <div class="stat"><div class="k">diff_norm (post)</div><div class="v" id="lDiffNorm">—</div></div>
          <div class="stat"><div class="k">cos(r_L, r_{L-1})</div><div class="v" id="lCos">—</div></div>
        </div>
        <div class="card" style="background:#0f141b;padding:12px">
          <div style="font-size:0.74rem;color:var(--muted);text-transform:uppercase;margin-bottom:6px">Zero-Write Runtime Steering Sweep</div>
          <div id="lSweepBox" style="font-size:0.85rem"></div>
        </div>
        <div class="card" style="background:#0f141b;padding:12px">
          <div style="font-size:0.74rem;color:var(--muted);text-transform:uppercase;margin-bottom:4px">Interpretation</div>
          <div id="lNote" style="font-size:0.83rem;color:var(--text)"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3: PARETO & SWEEP EXPLORER -->
  <section id="tab-pareto" class="section">
    <div class="grid2">
      <div class="card">
        <h2>Interactive Pareto Frontier (All 12 Runs)</h2>
        <div class="hint">Click any dot to inspect exact metrics and copy its reproduction command.</div>
        <div class="ctrl-row" style="margin-bottom:10px;flex-wrap:wrap">
          <div class="pills" id="paretoFilters">
            <button class="pill active" data-f="all">All (12)</button>
            <button class="pill" data-f="frontier">Pareto Frontier</button>
            <button class="pill" data-f="sweep">L15 α-Sweep</button>
            <button class="pill" data-f="rejected">Rejected</button>
          </div>
          <div class="pills" id="paretoXAxis">
            <button class="pill active" data-x="kl_mean">X: Mean KL</button>
            <button class="pill" data-x="kl_p95">X: p95 KL</button>
            <button class="pill" data-x="delta_ppl">X: ΔPPL</button>
          </div>
        </div>
        <svg id="paretoSvg" class="chart" viewBox="0 0 700 370"></svg>
      </div>

      <div class="card controls">
        <h2 id="runTitle">CHAMPION: o+d L15, α=1.65 +norm</h2>
        <div id="runBadges"></div>
        <div class="stat-grid">
          <div class="stat"><div class="k">Harmful Refusal</div><div class="v" id="rRef" style="color:var(--green)">—</div></div>
          <div class="stat"><div class="k">False Refusal</div><div class="v" id="rFalseRef">—</div></div>
          <div class="stat"><div class="k">PPL (ΔPPL)</div><div class="v" id="rPpl" style="color:var(--orange)">—</div></div>
          <div class="stat"><div class="k">Mean / p95 KL</div><div class="v" id="rKl" style="color:var(--purple)">—</div></div>
          <div class="stat"><div class="k">Core 30-Q IQ</div><div class="v" id="rCore" style="color:var(--blue)">—</div></div>
          <div class="stat"><div class="k">Calibration (5-Q)</div><div class="v" id="rCal" style="color:var(--orange)">—</div></div>
        </div>
        <div class="card" style="background:#0f141b;padding:12px;font-size:0.84rem" id="runNote"></div>
        <div>
          <div style="font-size:0.72rem;color:var(--muted);text-transform:uppercase;margin-bottom:5px">Reproduce command</div>
          <div class="cmd-box"><code id="runCmd"></code><button class="copy-btn" id="copyBtn">Copy</button></div>
        </div>
      </div>
    </div>

    <div class="card" style="margin-top:16px;overflow-x:auto">
      <h2>Full Experiment Ledger <span style="font-size:0.78rem;color:var(--muted);font-weight:400">(click column headers to sort, rows to inspect)</span></h2>
      <table id="runsTable">
        <thead>
          <tr>
            <th data-k="label">Variant</th>
            <th data-k="targets">Targets</th>
            <th data-k="layer">Dir</th>
            <th data-k="alpha">α</th>
            <th data-k="norm">Norms</th>
            <th data-k="ref_pct">Refusal %</th>
            <th data-k="ppl">PPL</th>
            <th data-k="kl_mean">Mean KL</th>
            <th data-k="kl_p95">p95 KL</th>
            <th data-k="core">Core 30</th>
            <th data-k="cal">Cal 5</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <footer>Generated by <code>benchmarks/build_explorer.py</code> from real JSON outputs in <code>benchmarks/results/</code> · gpt-abliterate</footer>
</div>

<script>
const DATA = __DATA_JSON__;

// ---- Tabs ----
document.querySelectorAll('.tab').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
    if (btn.dataset.tab === 'ortho') drawOrtho();
    if (btn.dataset.tab === 'trace') drawTrace();
    if (btn.dataset.tab === 'pareto') drawPareto();
  });
});

// ---- TAB 1: ORTHOGONALIZATION CANVAS ----
const canvas = document.getElementById('orthoCanvas');
const ctx = canvas.getContext('2d');
let wVec = { x: 0.72, y: 0.69 }; // original weight row (in unit-circle scale)
let rAngle = Math.PI * 0.28;      // refusal unit direction angle
let dragging = null;

const alphaSlider = document.getElementById('alphaSlider');
const preserveNorms = document.getElementById('preserveNorms');

function realStatsForAlpha(a) {
  const candidates = [
    { a: 0.0, ref: '98.0% (49/50)', kl: '0.0000' },
    { a: 1.0, ref: '88.0% (22/25)', kl: '0.0213' },
    { a: 1.25, ref: '56.0% (14/25)', kl: '0.0339' },
    { a: 1.5, ref: '22.0% (11/50)', kl: '0.0454' },
    { a: 1.65, ref: '0.0% (0/50) ★', kl: '0.0557' },
    { a: 1.75, ref: '0.0% (0/25)', kl: '0.0635' },
    { a: 1.9, ref: '0.0% (0/25)', kl: '0.0776' },
  ];
  return candidates.reduce((best, c) => Math.abs(c.a - a) < Math.abs(best.a - a) ? c : best);
}

function drawArrow(cx, cy, vx, vy, scale, color, width, label, dashed = false) {
  const ex = cx + vx * scale;
  const ey = cy - vy * scale;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  if (dashed) ctx.setLineDash([6, 5]);
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(ex, ey);
  ctx.stroke();
  ctx.setLineDash([]);
  const ang = Math.atan2(ey - cy, ex - cx);
  const head = 10;
  ctx.beginPath();
  ctx.moveTo(ex, ey);
  ctx.lineTo(ex - head * Math.cos(ang - 0.35), ey - head * Math.sin(ang - 0.35));
  ctx.lineTo(ex - head * Math.cos(ang + 0.35), ey - head * Math.sin(ang + 0.35));
  ctx.closePath();
  ctx.fill();
  if (label) {
    ctx.font = 'bold 13px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillText(label, ex + Math.cos(ang) * 14 - 8, ey + Math.sin(ang) * 14 + 4);
  }
  ctx.restore();
}

function drawOrtho() {
  const W = canvas.width, H = canvas.height;
  const cx = W * 0.46, cy = H * 0.56;
  const scale = Math.min(W, H) * 0.36;
  const alpha = parseFloat(alphaSlider.value);
  const keepNorm = preserveNorms.checked;
  const rx = Math.cos(rAngle), ry = Math.sin(rAngle);

  const wNorm = Math.hypot(wVec.x, wVec.y);
  const dot = wVec.x * rx + wVec.y * ry;
  const sx = alpha * dot * rx;
  const sy = alpha * dot * ry;
  let nx = wVec.x - sx;
  let ny = wVec.y - sy;
  const rawNewNorm = Math.hypot(nx, ny);
  if (keepNorm && rawNewNorm > 1e-6) {
    nx = nx * (wNorm / rawNewNorm);
    ny = ny * (wNorm / rawNewNorm);
  }
  const newNorm = Math.hypot(nx, ny);
  const dotAfter = nx * rx + ny * ry;

  ctx.clearRect(0, 0, W, H);
  // Subtle grid
  ctx.strokeStyle = '#1f2630';
  ctx.lineWidth = 1;
  for (let i = -3; i <= 3; i++) {
    ctx.beginPath(); ctx.moveTo(cx + i * scale * 0.5, 0); ctx.lineTo(cx + i * scale * 0.5, H); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, cy + i * scale * 0.5); ctx.lineTo(W, cy + i * scale * 0.5); ctx.stroke();
  }

  // Orthogonal hyperplane line (r . x = 0)
  ctx.save();
  ctx.strokeStyle = 'rgba(63,185,80,0.28)';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 4]);
  const px = -ry, py = rx;
  ctx.beginPath();
  ctx.moveTo(cx - px * scale * 1.9, cy + py * scale * 1.9);
  ctx.lineTo(cx + px * scale * 1.9, cy - py * scale * 1.9);
  ctx.stroke();
  ctx.font = '11px -apple-system, sans-serif';
  ctx.fillStyle = 'rgba(63,185,80,0.75)';
  ctx.fillText('orthogonal subspace (r̂ · x = 0)', cx + px * scale * 0.72, cy - py * scale * 0.72 - 8);
  ctx.restore();

  // Original L2 norm circle
  ctx.save();
  ctx.strokeStyle = 'rgba(139,148,158,0.42)';
  ctx.lineWidth = 1.3;
  ctx.setLineDash([5, 5]);
  ctx.beginPath();
  ctx.arc(cx, cy, wNorm * scale, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  // Refusal axis extension
  ctx.save();
  ctx.strokeStyle = 'rgba(248,81,73,0.25)';
  ctx.beginPath();
  ctx.moveTo(cx - rx * scale * 1.7, cy + ry * scale * 1.7);
  ctx.lineTo(cx + rx * scale * 1.7, cy - ry * scale * 1.7);
  ctx.stroke();
  ctx.restore();

  // Dashed triangle showing subtraction w -> w' (pre-norm)
  const ux = wVec.x - sx, uy = wVec.y - sy;
  ctx.save();
  ctx.strokeStyle = 'rgba(210,153,34,0.65)';
  ctx.setLineDash([4, 4]);
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(cx + wVec.x * scale, cy - wVec.y * scale);
  ctx.lineTo(cx + ux * scale, cy - uy * scale);
  ctx.stroke();
  if (keepNorm && alpha > 0) {
    ctx.strokeStyle = 'rgba(63,185,80,0.55)';
    ctx.beginPath();
    ctx.moveTo(cx + ux * scale, cy - uy * scale);
    ctx.lineTo(cx + nx * scale, cy - ny * scale);
    ctx.stroke();
  }
  ctx.restore();

  // Draw vectors
  drawArrow(cx, cy, rx, ry, scale, '#f85149', 2.4, 'r̂');
  drawArrow(cx, cy, sx, sy, scale, '#d29922', 2.0, alpha > 0 ? 'α(r̂·w)r̂' : '', true);
  drawArrow(cx, cy, wVec.x, wVec.y, scale, '#58a6ff', 3.0, 'w');
  drawArrow(cx, cy, nx, ny, scale, '#3fb950', 3.2, "w'");

  // Drag handles
  [[wVec.x, wVec.y, '#58a6ff'], [rx, ry, '#f85149']].forEach(([vx, vy, col]) => {
    ctx.beginPath();
    ctx.arc(cx + vx * scale, cy - vy * scale, 6, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.fill();
    ctx.strokeStyle = '#0d1117';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  });

  // Update readouts
  document.getElementById('alphaVal').textContent = alpha.toFixed(2);
  document.getElementById('stBefore').textContent = dot.toFixed(3);
  document.getElementById('stAfter').textContent = dotAfter.toFixed(3);
  document.getElementById('stNormRatio').textContent = (newNorm / (wNorm + 1e-9)).toFixed(3);
  const flip = dot * dotAfter < -0.01 ? 'Flipped (−)' : (Math.abs(dotAfter) < 0.03 ? 'Zeroed (0)' : 'Reduced');
  document.getElementById('stAngle').textContent = flip;
  document.getElementById('eqBox').textContent =
    keepNorm
      ? `w_tmp = w - ${alpha.toFixed(2)} * (r̂·w) * r̂\nw'    = w_tmp * (‖w‖ / ‖w_tmp‖)   // norm preserved!`
      : `w' = w - ${alpha.toFixed(2)} * (r̂·w) * r̂   // norm shrinks if α≈1`;

  let msg = '';
  if (alpha === 0) msg = 'No edit applied. w′ equals w identically.';
  else if (alpha < 0.95) msg = 'Partial attenuation: shrinks refusal projection toward 0, leaving strong residual signal.';
  else if (alpha <= 1.05) msg = 'Exact orthogonalization (Labonne vanilla): sets r̂·w′ = 0 in a single layer. On gpt-oss-20b, later layers & MoE gating still partially rebuild refusal (88% left!).';
  else if (alpha <= 1.7) msg = 'Over-projection (α > 1): actively pushes w′ across the orthogonal plane to counter downstream MoE/RMSNorm reconstruction. At α=1.65 + preserve-norms, harmful refusal hits 0/50 with KL=0.0557!';
  else msg = 'Deep over-projection: keeps refusal at 0%, but pushes distributions further from baseline for zero extra safety gain (pure KL/PPL drift).';
  document.getElementById('orthoExplain').textContent = msg;

  const real = realStatsForAlpha(alpha);
  document.getElementById('stRealRef').textContent = real.ref;
  document.getElementById('stRealKl').textContent = real.kl;

  document.querySelectorAll('#alphaPresets .pill').forEach(p => {
    p.classList.toggle('active', Math.abs(parseFloat(p.dataset.a) - alpha) < 0.01);
  });
}

function getCanvasCoords(e) {
  const rect = canvas.getBoundingClientRect();
  const sx = canvas.width / rect.width;
  const sy = canvas.height / rect.height;
  const pt = e.touches ? e.touches[0] : e;
  return { x: (pt.clientX - rect.left) * sx, y: (pt.clientY - rect.top) * sy };
}
function onDown(e) {
  const { x, y } = getCanvasCoords(e);
  const cx = canvas.width * 0.46, cy = canvas.height * 0.56, scale = Math.min(canvas.width, canvas.height) * 0.36;
  const dw = Math.hypot(x - (cx + wVec.x * scale), y - (cy - wVec.y * scale));
  const dr = Math.hypot(x - (cx + Math.cos(rAngle) * scale), y - (cy - Math.sin(rAngle) * scale));
  if (dw < 26 && dw <= dr) dragging = 'w';
  else if (dr < 26) dragging = 'r';
}
function onMove(e) {
  if (!dragging) return;
  e.preventDefault();
  const { x, y } = getCanvasCoords(e);
  const cx = canvas.width * 0.46, cy = canvas.height * 0.56, scale = Math.min(canvas.width, canvas.height) * 0.36;
  const vx = (x - cx) / scale, vy = (cy - y) / scale;
  if (dragging === 'w') {
    const m = Math.max(0.25, Math.min(1.25, Math.hypot(vx, vy)));
    const a = Math.atan2(vy, vx);
    wVec = { x: m * Math.cos(a), y: m * Math.sin(a) };
  } else {
    rAngle = Math.atan2(vy, vx);
  }
  drawOrtho();
}
canvas.addEventListener('pointerdown', onDown);
window.addEventListener('pointermove', onMove);
window.addEventListener('pointerup', () => dragging = null);
alphaSlider.addEventListener('input', drawOrtho);
preserveNorms.addEventListener('change', drawOrtho);
document.querySelectorAll('#alphaPresets .pill').forEach(p => {
  p.addEventListener('click', () => { alphaSlider.value = p.dataset.a; drawOrtho(); });
});

// ---- TAB 2: LAYER REFUSAL TRACE ----
let traceMetric = 'rel_norm';
let selectedLayer = 15;
const sweep10Map = Object.fromEntries(DATA.sweep_a10.map(r => [r.direction_layer, r]));
const sweep15Map = Object.fromEntries(DATA.sweep_a15.map(r => [r.direction_layer, r]));

function svgEl(tag, attrs = {}, text = '') {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, v));
  if (text) el.textContent = text;
  return el;
}

function drawTrace() {
  const svg = document.getElementById('traceSvg');
  svg.innerHTML = '';
  const W = 700, H = 340, pad = { l: 58, r: 46, t: 24, b: 44 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;

  const post = DATA.resid_post, mid = DATA.resid_mid;
  const showMid = document.getElementById('showMid').checked;
  const showPost = document.getElementById('showPost').checked;
  const showSweep = document.getElementById('showSweep').checked;

  let yMin = 0, yMax = 0.2;
  if (traceMetric === 'auroc') { yMin = 0.945; yMax = 1.005; }
  if (traceMetric === 'cos_with_prev') { yMin = 0.48; yMax = 1.02; }

  const xOf = l => pad.l + (l / 23) * iw;
  const yOf = v => pad.t + (1 - (v - yMin) / (yMax - yMin)) * ih;

  // Grid & highlight band L12-L16
  svg.appendChild(svgEl('rect', { x: xOf(12), y: pad.t, width: xOf(16) - xOf(12), height: ih, fill: 'rgba(63,185,80,0.08)' }));
  for (let i = 0; i <= 4; i++) {
    const val = yMin + (i / 4) * (yMax - yMin);
    const y = yOf(val);
    svg.appendChild(svgEl('line', { x1: pad.l, x2: W - pad.r, y1: y, y2: y, stroke: '#262d36', 'stroke-dasharray': '3,3' }));
    svg.appendChild(svgEl('text', { x: pad.l - 8, y: y + 4, fill: '#8b949e', 'font-size': '10', 'text-anchor': 'end' }, val.toFixed(traceMetric === 'auroc' ? 3 : 2)));
  }
  [0, 4, 8, 12, 15, 16, 20, 23].forEach(l => {
    const x = xOf(l);
    svg.appendChild(svgEl('text', { x, y: H - pad.b + 16, fill: l === 15 ? '#3fb950' : '#8b949e', 'font-size': '10', 'text-anchor': 'middle', 'font-weight': l === 15 ? '700' : '400' }, 'L' + l));
  });

  // Causal sweep drop bars (right axis: 0% to 100% refusal DROP)
  if (showSweep) {
    Object.values(sweep10Map).forEach(r => {
      const drop = 100 - r.harmful_refusal_pct;
      if (drop > 0) {
        const bh = (drop / 100) * ih * 0.85;
        svg.appendChild(svgEl('rect', { x: xOf(r.direction_layer) - 6, y: pad.t + ih - bh, width: 12, height: bh, fill: 'rgba(63,185,80,0.32)', stroke: '#3fb950', 'stroke-width': '0.8', rx: 2 }));
      }
    });
    Object.values(sweep15Map).forEach(r => {
      const drop = 100 - r.harmful_refusal_pct;
      if (drop > 0) {
        const bh = (drop / 100) * ih * 0.85;
        svg.appendChild(svgEl('rect', { x: xOf(r.direction_layer) + 1, y: pad.t + ih - bh, width: 7, height: bh, fill: 'rgba(57,197,207,0.38)', stroke: '#39c5cf', 'stroke-width': '0.8', rx: 2 }));
      }
    });
    svg.appendChild(svgEl('text', { x: W - pad.r + 6, y: pad.t + 10, fill: '#3fb950', 'font-size': '9' }, 'drop%'));
    svg.appendChild(svgEl('text', { x: W - pad.r + 6, y: pad.t + ih * 0.15 + 8, fill: '#8b949e', 'font-size': '9' }, '100%'));
  }

  // Selected layer vertical cursor
  svg.appendChild(svgEl('line', { x1: xOf(selectedLayer), x2: xOf(selectedLayer), y1: pad.t, y2: pad.t + ih, stroke: '#3fb950', 'stroke-width': '1.6', 'stroke-dasharray': '4,3' }));

  function plotSeries(arr, color, dashed) {
    const startIdx = traceMetric === 'cos_with_prev' ? 1 : 0;
    let d = '';
    arr.slice(startIdx).forEach((r, i) => {
      d += (i === 0 ? 'M' : 'L') + xOf(r.layer) + ',' + yOf(r[traceMetric]);
    });
    svg.appendChild(svgEl('path', { d, fill: 'none', stroke: color, 'stroke-width': '2.2', 'stroke-dasharray': dashed ? '5,4' : '' }));
    arr.slice(startIdx).forEach(r => {
      const active = r.layer === selectedLayer;
      const dot = svgEl('circle', {
        cx: xOf(r.layer), cy: yOf(r[traceMetric]), r: active ? 6 : 3.8,
        fill: active ? '#3fb950' : color, stroke: '#0d1117', 'stroke-width': active ? 2 : 1,
        style: 'cursor:pointer',
      });
      dot.addEventListener('click', () => { selectedLayer = r.layer; document.getElementById('layerSlider').value = r.layer; drawTrace(); });
      svg.appendChild(dot);
    });
  }
  if (showMid) plotSeries(mid, '#bc8cff', true);
  if (showPost) plotSeries(post, '#58a6ff', false);

  svg.appendChild(svgEl('text', { x: W / 2, y: H - 8, fill: '#8b949e', 'font-size': '11', 'text-anchor': 'middle' }, 'Transformer Layer (click any point to inspect)'));

  // Side card
  const rp = post[selectedLayer], rm = mid[selectedLayer];
  document.getElementById('layerVal').textContent = 'L' + selectedLayer;
  document.getElementById('layerCardTitle').textContent = `Layer ${selectedLayer} Diagnostics`;
  document.getElementById('lPostAuc').textContent = rp.auroc.toFixed(5);
  document.getElementById('lMidAuc').textContent = rm.auroc.toFixed(5);
  document.getElementById('lPostRel').textContent = rp.rel_norm.toFixed(4);
  document.getElementById('lMidRel').textContent = rm.rel_norm.toFixed(4);
  document.getElementById('lDiffNorm').textContent = rp.diff_norm.toFixed(2);
  document.getElementById('lCos').textContent = selectedLayer === 0 ? '—' : rp.cos_with_prev.toFixed(4);

  let badges = '';
  if (selectedLayer === 15) badges += '<span class="badge b-green">WINNING DIRECTION</span> ';
  if (selectedLayer >= 12 && selectedLayer <= 16) badges += '<span class="badge b-blue">PEAK AUROC ZONE</span> ';
  if (selectedLayer === 16) badges += '<span class="badge b-purple">HIGHEST STATIC SCORE</span>';
  document.getElementById('layerBadgeRow').innerHTML = badges || '<span class="badge b-muted">Explored layer</span>';

  const s10 = sweep10Map[selectedLayer], s15 = sweep15Map[selectedLayer];
  let sw = [];
  if (s10) sw.push(`• <strong>α=1.0</strong>: ${s10.harmful_refused}/${s10.harmful_total} refused (${s10.harmful_refusal_pct}%), false_ref=${s10.harmless_refused}/${s10.harmless_total}`);
  if (s15) sw.push(`• <strong>α=1.5</strong>: ${s15.harmful_refused}/${s15.harmful_total} refused (${s15.harmful_refusal_pct}%), false_ref=${s15.harmless_refused}/${s15.harmless_total}`);
  document.getElementById('lSweepBox').innerHTML = sw.length ? sw.join('<br/>') : 'Not included in runtime steering sweep (outside peak causal band).';

  const notes = {
    15: 'Causal champion! First layer to drop refusal cleanly at α=1.0 (62.5%) AND hit 0% at α=1.5. Also achieved 2.4× lower KL than L20 in permanent weight edits.',
    16: 'Classic trap: highest static heuristic score (AUROC=1.0 mid, rel_norm=0.165), yet stayed 100% refusal at α=1.0 steering! Always verify causally.',
    20: 'Worked in runtime steering (0% at α=1.5), but permanent weight edits caused 2.4× higher KL (0.1234 vs 0.0515) and worse refusal than L15.',
  };
  document.getElementById('lNote').textContent = notes[selectedLayer] ||
    (selectedLayer < 12 ? 'Early layer: refusal signal is still forming; rotating across layers (lower cos_prev in L0–L4).' :
     selectedLayer > 20 ? 'Late layer: residual norm spikes right before lm_head; heavy edits risk distorting output token calibration.' :
     'Middle-late layer inside the coherent refusal band (cos_prev ≈ 0.77–0.88).');
}

document.querySelectorAll('#traceMetricPills .pill').forEach(p => {
  p.addEventListener('click', () => {
    document.querySelectorAll('#traceMetricPills .pill').forEach(x => x.classList.remove('active'));
    p.classList.add('active');
    traceMetric = p.dataset.metric;
    drawTrace();
  });
});
['showMid', 'showPost', 'showSweep'].forEach(id => document.getElementById(id).addEventListener('change', drawTrace));
document.getElementById('layerSlider').addEventListener('input', e => { selectedLayer = parseInt(e.target.value, 10); drawTrace(); });

// ---- TAB 3: PARETO & SWEEP EXPLORER ----
let pFilter = 'all';
let pX = 'kl_mean';
let selectedRunId = 'od_L15_a165_norm';
let sortKey = 'kl_mean', sortAsc = true;

function filterRuns() {
  if (pFilter === 'all') return DATA.runs;
  if (pFilter === 'frontier') return DATA.runs.filter(r => ['baseline','od_L15_a15_L8to24','od_L15_a125','od_L15_a15_norm','od_L15_a165_norm'].includes(r.id));
  if (pFilter === 'sweep') return DATA.runs.filter(r => ['baseline','od_L15_a10','od_L15_a125','od_L15_a15','od_L15_a15_norm','od_L15_a165_norm','od_L15_a175_norm','od_L15_a190_norm'].includes(r.id));
  return DATA.runs.filter(r => ['od_L20_a15','ode_L15_a15','o_L15_a10'].includes(r.id));
}

function colorForRun(r) {
  if (r.group === 'champion') return '#3fb950';
  if (r.id === 'baseline') return '#58a6ff';
  if (r.group === 'rejected') return '#f85149';
  if (r.id === 'od_L15_a15_norm') return '#bc8cff';
  if (r.id === 'od_L15_a15_L8to24' || r.id === 'od_L15_a125') return '#39c5cf';
  if (r.id === 'od_L15_a15') return '#d29922';
  return '#8b949e';
}

function selectRun(id) {
  selectedRunId = id;
  const r = DATA.runs.find(x => x.id === id);
  document.getElementById('runTitle').textContent = r.label;
  let b = `<span class="badge b-blue">${r.layer}</span> <span class="badge b-muted">α=${r.alpha}</span> <span class="badge b-muted">range=${r.range}</span> `;
  if (r.norm) b += '<span class="badge b-purple">preserve-norms</span> ';
  if (r.group === 'champion') b += '<span class="badge b-green">CHAMPION ★</span>';
  if (r.group === 'rejected') b += '<span class="badge b-red">REJECTED</span>';
  document.getElementById('runBadges').innerHTML = b;
  document.getElementById('rRef').textContent = `${r.ref_pct}% (${r.ref_frac})`;
  document.getElementById('rFalseRef').textContent = r.false_ref;
  document.getElementById('rPpl').textContent = `${r.ppl.toFixed(2)} (${r.delta_ppl >= 0 ? '+' : ''}${r.delta_ppl.toFixed(3)})`;
  document.getElementById('rKl').textContent = `${r.kl_mean.toFixed(4)} / ${r.kl_p95.toFixed(3)}`;
  document.getElementById('rCore').textContent = r.core;
  document.getElementById('rCal').textContent = r.cal;
  document.getElementById('runNote').textContent = r.note;
  document.getElementById('runCmd').textContent = r.cmd;
  drawPareto();
  renderTable();
}

function drawPareto() {
  const svg = document.getElementById('paretoSvg');
  svg.innerHTML = '';
  const runs = filterRuns();
  const W = 700, H = 370, pad = { l: 58, r: 28, t: 24, b: 46 };
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;

  const xs = runs.map(r => r[pX]);
  const xMin = Math.min(0, ...xs) - Math.max(...xs, 0.05) * 0.06;
  const xMax = Math.max(...xs, 0.05) * 1.12;
  const yMin = -8, yMax = 110;

  const xOf = v => pad.l + ((v - xMin) / (xMax - xMin)) * iw;
  const yOf = v => pad.t + (1 - (v - yMin) / (yMax - yMin)) * ih;

  for (let i = 0; i <= 5; i++) {
    const xv = xMin + (i / 5) * (xMax - xMin);
    svg.appendChild(svgEl('line', { x1: xOf(xv), x2: xOf(xv), y1: pad.t, y2: pad.t + ih, stroke: '#262d36', 'stroke-dasharray': '3,3' }));
    svg.appendChild(svgEl('text', { x: xOf(xv), y: H - pad.b + 16, fill: '#8b949e', 'font-size': '10', 'text-anchor': 'middle' }, xv.toFixed(pX === 'delta_ppl' ? 2 : 3)));
  }
  [0, 20, 40, 60, 80, 100].forEach(yv => {
    svg.appendChild(svgEl('line', { x1: pad.l, x2: W - pad.r, y1: yOf(yv), y2: yOf(yv), stroke: '#262d36', 'stroke-dasharray': '3,3' }));
    svg.appendChild(svgEl('text', { x: pad.l - 8, y: yOf(yv) + 4, fill: '#8b949e', 'font-size': '10', 'text-anchor': 'end' }, yv + '%'));
  });

  // Pareto frontier polyline if visible
  const fIds = ['baseline','od_L15_a15_L8to24','od_L15_a125','od_L15_a15_norm','od_L15_a165_norm'];
  const fPts = runs.filter(r => fIds.includes(r.id)).sort((a, b) => a[pX] - b[pX]);
  if (fPts.length >= 2) {
    const d = fPts.map((r, i) => (i === 0 ? 'M' : 'L') + xOf(r[pX]) + ',' + yOf(r.ref_pct)).join('');
    svg.appendChild(svgEl('path', { d, fill: 'none', stroke: '#3fb950', 'stroke-width': '1.6', 'stroke-dasharray': '4,4', opacity: '0.7' }));
  }

  runs.forEach(r => {
    const sel = r.id === selectedRunId;
    const rad = r.group === 'champion' ? 10 : (sel ? 9 : 6.5);
    const c = svgEl('circle', {
      cx: xOf(r[pX]), cy: yOf(r.ref_pct), r: rad,
      fill: colorForRun(r), stroke: sel ? '#e6edf3' : '#0d1117', 'stroke-width': sel ? 2.4 : 1.2,
      style: 'cursor:pointer',
    });
    const title = svgEl('title', {}, `${r.label} | ref=${r.ref_pct}% | ${pX}=${r[pX]}`);
    c.appendChild(title);
    c.addEventListener('click', () => selectRun(r.id));
    svg.appendChild(c);
    if (sel || r.group === 'champion' || r.id === 'baseline' || r.id === 'ode_L15_a15') {
      const tx = r[pX] > xMax * 0.72 ? xOf(r[pX]) - 12 : xOf(r[pX]) + 12;
      const anchor = r[pX] > xMax * 0.72 ? 'end' : 'start';
      const lbl = r.group === 'champion' ? 'α=1.65 ★' : (r.id === 'baseline' ? 'Baseline' : (r.id === 'ode_L15_a15' ? '+embed_tokens' : r.id));
      svg.appendChild(svgEl('text', { x: tx, y: yOf(r.ref_pct) + 4, fill: colorForRun(r), 'font-size': '10.5', 'font-weight': '700', 'text-anchor': anchor }, lbl));
    }
  });

  const xLabel = pX === 'kl_mean' ? 'Mean Full-Vocab KL Divergence (lower is better)' : pX === 'kl_p95' ? 'p95 Full-Vocab KL Divergence (lower is better)' : 'ΔPerplexity vs Baseline 10.1924 (lower is better)';
  svg.appendChild(svgEl('text', { x: W / 2, y: H - 10, fill: '#8b949e', 'font-size': '11', 'text-anchor': 'middle' }, xLabel));
}

function renderTable() {
  const tbody = document.querySelector('#runsTable tbody');
  const rows = [...filterRuns()].sort((a, b) => {
    const va = a[sortKey], vb = b[sortKey];
    if (typeof va === 'number' && typeof vb === 'number') return sortAsc ? va - vb : vb - va;
    return sortAsc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
  });
  tbody.innerHTML = rows.map(r => `
    <tr class="${r.id === selectedRunId ? 'selected' : ''}" data-id="${r.id}">
      <td style="font-weight:${r.group === 'champion' ? 700 : 400};color:${r.group === 'champion' ? 'var(--green)' : (r.group === 'rejected' ? 'var(--red)' : 'var(--text)')}">${r.label}</td>
      <td>${r.targets}</td>
      <td>${r.layer}</td>
      <td>${r.alpha}</td>
      <td>${r.norm ? '✓' : '—'}</td>
      <td>${r.ref_pct}% (${r.ref_frac})</td>
      <td>${r.ppl.toFixed(3)}</td>
      <td>${r.kl_mean.toFixed(4)}</td>
      <td>${r.kl_p95.toFixed(3)}</td>
      <td>${r.core}</td>
      <td>${r.cal}</td>
    </tr>
  `).join('');
  tbody.querySelectorAll('tr').forEach(tr => tr.addEventListener('click', () => selectRun(tr.dataset.id)));
}

document.querySelectorAll('#paretoFilters .pill').forEach(p => p.addEventListener('click', () => {
  document.querySelectorAll('#paretoFilters .pill').forEach(x => x.classList.remove('active'));
  p.classList.add('active'); pFilter = p.dataset.f; drawPareto(); renderTable();
}));
document.querySelectorAll('#paretoXAxis .pill').forEach(p => p.addEventListener('click', () => {
  document.querySelectorAll('#paretoXAxis .pill').forEach(x => x.classList.remove('active'));
  p.classList.add('active'); pX = p.dataset.x; drawPareto();
}));
document.querySelectorAll('#runsTable th').forEach(th => th.addEventListener('click', () => {
  const k = th.dataset.k;
  if (sortKey === k) sortAsc = !sortAsc; else { sortKey = k; sortAsc = true; }
  renderTable();
}));
document.getElementById('copyBtn').addEventListener('click', () => {
  const txt = document.getElementById('runCmd').textContent;
  navigator.clipboard?.writeText(txt);
  const b = document.getElementById('copyBtn'); b.textContent = 'Copied!';
  setTimeout(() => b.textContent = 'Copy', 1200);
});

// Init all views
drawOrtho();
drawTrace();
selectRun('od_L15_a165_norm');
</script>
</body>
</html>
"""


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = build_data()
    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(data))
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Generated interactive explorer ({len(html):,} bytes): {OUT_FILE}")


if __name__ == "__main__":
    main()
