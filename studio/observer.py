#!/usr/bin/env python3
"""Phase 1 Read-only Observer (GPT v0.3/v0.4 approved scope).

Renders a static snapshot page (observer.html) with six zones —
Project / Entity / Neural / Body / Simulation Monitor / Experiment Viewer —
from real data only: the entity demo_store, phase0/results/*.json and the
Gate C confirmatory summary (20 seeds 100-119).

UI read-only isolation: this module holds no simulation/entity truth and has
no write path. build() only reads the store and result files; it never calls
EntityStore.execute()/_save() and never mutates the store (verified by
test_studio.py hashing the store before/after). Any future interactive UI
must go through command_gateway.CommandGateway on its read-only channel;
write commands live on a separate, explicitly constructed channel.
"""
import glob
import html
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "entity"))
from adnl_entity import EntityStore  # noqa: E402

STATIC_BASELINE_M = 0.304  # 静止基线 (Gate C confirmatory protocol)


def _load_results():
    results = {}
    rdir = os.path.join(ROOT, "phase0", "results")
    for path in sorted(glob.glob(os.path.join(rdir, "*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                results[os.path.basename(path)] = json.load(f)
        except Exception:
            pass
    return results


def _gate_c(results):
    """Gate C confirmatory figures, computed from the real result files."""
    summary = results.get("confirmatory_summary.json", {})
    rows = []
    for name in sorted(results):
        if name.startswith("confirmatory_") and name != "confirmatory_summary.json":
            rows.extend(results[name])
    rows.sort(key=lambda r: r["kernel_seed"])
    n = summary.get("n", len(rows))
    return {
        "n": n,
        "post_median": summary.get("post_median"),
        "median_improvement_pct": summary.get("median_improvement_pct"),
        "ci95_pct": summary.get("ci95_pct", []),
        "seeds_improved_vs_frozen": summary.get("seeds_improved_vs_frozen"),
        "seeds_improved_vs_static": summary.get("seeds_improved_vs_static"),
        "success_total": summary.get("success_total"),
        "success_trials": 20 * n,
        "static_baseline_m": STATIC_BASELINE_M,
        "status": "PARTIAL",
        "rows": rows,
        "failing_seeds": [r["kernel_seed"] for r in rows
                          if r["post_heldout"][0] >= STATIC_BASELINE_M],
    }


def collect(store_root):
    """Read-only snapshot data. Does not mutate the store."""
    store = EntityStore(store_root)
    results = _load_results()
    entities = []
    for e in store.entities.values():
        entities.append({
            "id": e.entity_id, "name": e.name, "lifecycle": e.lifecycle,
            "origin": e.origin, "model": e.model_id,
            "model_version": e.model_version,
            "embodied": e.body_binding is not None,
            "body": e.body_binding, "interfaces": e.interface_bindings,
            "development_stage": e.development_state.get("stage"),
            "experience": e.cognitive_state.get("experience_count", 0),
            "history_events": len(store.history(e.entity_id)),
            "transitions": len(e.development_state.get("embodiment_history", [])),
        })
    return {
        "snapshot_tick": int(time.time()),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "entities": entities,
        "models": [m.__dict__ for m in store.models.values()],
        "instances": [i.__dict__ for i in store.instances.values()],
        "versions": len(store.versions),
        "results_files": sorted(results.keys()),
        "gate_c": _gate_c(results),
    }


def _esc(obj):
    return html.escape(json.dumps(obj, indent=1, ensure_ascii=False))


def render(data):
    g = data["gate_c"]
    ci = g["ci95_pct"]
    gate_line = (
        f"Gate C {g['status']} · 中位数改善 {g['median_improvement_pct']:.1f}% "
        f"CI[{ci[0]:.1f}, {ci[1]:.1f}] · 优于冻结 {g['seeds_improved_vs_frozen']}/{g['n']} · "
        f"优于静止 {g['seeds_improved_vs_static']}/{g['n']}（门槛 16/20，未达）· "
        f"成功 {g['success_total']}/{g['success_trials']} · "
        f"post 中位数 {g['post_median']:.4f} m · 静止基线 {g['static_baseline_m']} m"
    )
    seed_rows = "\n".join(
        f"<tr{' class=fail' if r['kernel_seed'] in g['failing_seeds'] else ''}>"
        f"<td>{r['kernel_seed']}</td><td>{r['pre_heldout'][0]:.3f}</td>"
        f"<td>{r['post_heldout'][0]:.3f}</td><td>{r['val_best']:.3f}</td>"
        f"<td>{r['post_heldout'][1]}</td>"
        f"<td>{'未优于静止' if r['kernel_seed'] in g['failing_seeds'] else '优于静止'}</td></tr>"
        for r in g["rows"])
    project = {
        "project": "ADNL Studio (开发平台) / ADNL = Artificial Developmental Neural Life System (架构)",
        "entities": len(data["entities"]), "models": len(data["models"]),
        "instances": len(data["instances"]), "versions": data["versions"],
        "results_files": data["results_files"],
    }
    neural = [{"name": m["name"], "architecture": m["architecture"],
               "brain_config": m["brain_config"], "capability": m["capability"],
               "version": m["version"]} for m in data["models"]]
    body = [{"entity": e["name"], "embodied": e["embodied"], "body": e["body"],
             "interfaces": e["interfaces"], "transitions": e["transitions"]}
            for e in data["entities"]]
    return f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>ADNL Studio — Read-only Observer</title>
<style>body{{background:#0a0a0a;color:#e8e8e8;font-family:system-ui;margin:0}}
header{{padding:14px 20px;border-bottom:1px solid #262626;display:flex;justify-content:space-between}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px;padding:16px}}
.card{{background:#111;border:1px solid #262626;border-radius:10px;padding:14px}}
h2{{font-size:13px;letter-spacing:.12em;color:#9a9a9a;margin:0 0 10px}}
.mono{{font-family:ui-monospace,monospace;font-size:12px;color:#bdbdbd;white-space:pre-wrap;word-break:break-all}}
.badge{{border:1px solid #3a3a3a;border-radius:20px;padding:1px 8px;font-size:11px}}
table{{border-collapse:collapse;font-size:12px}}td,th{{border:1px solid #262626;padding:2px 7px;text-align:right}}
tr.fail td{{color:#e08a8a}}
</style></head><body>
<header><div><b>ADNL Studio</b> <span class="badge">Phase 1 Read-only Observer</span></div>
<div class="mono">snapshot_tick={data['snapshot_tick']} · {data['generated_at']} · GUI holds no truth · read-only</div></header>
<div class="grid">
<section class="card" id="zone-project"><h2>Project</h2><div class="mono">{_esc(project)}</div></section>
<section class="card" id="zone-entity"><h2>Entity</h2><div class="mono">{_esc(data['entities'])}</div></section>
<section class="card" id="zone-neural"><h2>Neural</h2><div class="mono">{_esc(neural)}</div></section>
<section class="card" id="zone-body"><h2>Body</h2><div class="mono">{_esc(body)}</div></section>
<section class="card" id="zone-simulation-monitor"><h2>Simulation Monitor</h2><div class="mono">core: C++ LIF kernel (160-in) · MuJoCo two-joint arm · Phase 0
Gate A PASS · Gate B PASS
{html.escape(gate_line)}
未优于静止基线的种子: {g['failing_seeds']}</div></section>
<section class="card" id="zone-experiment-viewer"><h2>Experiment Viewer</h2>
<div class="mono">Gate C confirmatory: 20 seeds (100–119), held-out, 全自主无专家
{html.escape(gate_line)}</div>
<table><tr><th>seed</th><th>pre (m)</th><th>post (m)</th><th>val_best (m)</th><th>success/20</th><th>vs 静止 0.304m</th></tr>
{seed_rows}</table></section>
</div></body></html>"""


def build(store_root, out_path):
    """Render observer.html from a read-only snapshot; store is not mutated."""
    data = collect(store_root)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(render(data))
    return data


if __name__ == "__main__":
    demo = os.path.join(ROOT, "studio", "demo_store")
    s = EntityStore(demo)
    if not s.entities:  # first-run demo seed only; observer itself stays read-only
        m = s.execute({"command": "CreateModel", "name": "LIF-dev-1",
                       "architecture": "snn-lif",
                       "brain_config": {"neurons": 448, "inputs": 160}})["model_id"]
        a = s.execute({"command": "CreateEntity", "name": "Alpha", "model_id": m,
                       "mode": "embodied", "body": {"type": "two_joint_arm"}})["entity_id"]
        s.execute({"command": "CreateEntity", "name": "Beta", "model_id": m,
                   "mode": "non_embodied", "interfaces": ["text"]})
        s.execute({"command": "StartInstance", "entity_id": a})
    d = build(demo, os.path.join(ROOT, "studio", "observer.html"))
    print("observer built:", len(d["entities"]), "entities, tick", d["snapshot_tick"],
          "| Gate C", d["gate_c"]["status"],
          f"{d['gate_c']['median_improvement_pct']:.1f}%",
          f"frozen {d['gate_c']['seeds_improved_vs_frozen']}/{d['gate_c']['n']}",
          f"static {d['gate_c']['seeds_improved_vs_static']}/{d['gate_c']['n']}",
          f"success {d['gate_c']['success_total']}/{d['gate_c']['success_trials']}")
