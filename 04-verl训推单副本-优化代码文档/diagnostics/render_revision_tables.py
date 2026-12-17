#!/usr/bin/env python3
"""Render markdown tables from REVISION_5RUN_STATS.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARM_LABEL = {
    "3b_native_full": "3B native 正式（FULL_AND_PIECEWISE）",
    "3b_native_piecewise": "3B native + PIECEWISE（graph 对照）",
    "3b_shared": "3B shared 正式（PIECEWISE）",
    "3b_native_aligned": "3B native 对齐对照（PIECEWISE+contiguous+init=false+allocator=False）",
    "27b_native": "27B native 正式（fused GDN）",
    "27b_native_gdn_triton": "27B native 对齐对照（GDN triton+projection_contiguous）",
    "27b_shared": "27B shared 正式（triton 常规 GDN + add_fp32 norm）",
}


def fmt(v, nd=2):
    return "—" if v is None else f"{v:.{nd}f}"


def ci(m):
    if not m:
        return "—"
    c = m["bootstrap_ci95"]
    return f"[{c[0]:.2f}, {c[1]:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", type=Path, default=ROOT / "results/REVISION_5RUN_STATS.json")
    ap.add_argument("--output", type=Path, default=ROOT / "results/REVISION_TABLES.md")
    args = ap.parse_args()
    data = json.loads(args.stats.read_text())
    lines = ["## 5 次运行 run 级统计（自动生成）", ""]
    lines += ["| 臂 | n | 8 秒对齐峰值中位数 GiB [95% CI] | 最小–最大 | 基线中位数 | 增量中位数 [95% CI] | vLLM 加载合计中位数 | 逐节点峰值和中位数 | 稳态 gen 中位数 s [95% CI] | 稳态 step 中位数 s [95% CI] |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, d in data["arms"].items():
        m = d["metrics"]
        def med(k):
            return fmt(m[k]["median"]) if m.get(k) else "—"
        def rng(k):
            return f"{m[k]['min']:.2f}–{m[k]['max']:.2f}" if m.get(k) else "—"
        lines.append(
            f"| {ARM_LABEL.get(arm, arm)} | {d['n_runs']} | {med('coincident_peak_gib')} {ci(m.get('coincident_peak_gib'))} | {rng('coincident_peak_gib')} | "
            f"{med('baseline_sum_gib')} | {med('peak_increment_gib')} {ci(m.get('peak_increment_gib'))} | {med('vllm_loading_sum_gib')} | "
            f"{med('per_node_peak_sum_gib')} | {med('gen_steady_median_s')} {ci(m.get('gen_steady_median_s'))} | {med('step_steady_median_s')} {ci(m.get('step_steady_median_s'))} |"
        )
    lines += ["", "### 关键对照差值（a - b，run 级中位数差与 bootstrap 95% CI）", ""]
    lines += ["| 对照 | 指标 | a 中位数 | b 中位数 | 差 a-b | 95% CI |", "|---|---|---:|---:|---:|---:|"]
    for name, d in data["deltas"].items():
        for metric in ["coincident_peak_gib", "peak_increment_gib", "vllm_loading_sum_gib", "gen_steady_median_s", "step_steady_median_s"]:
            e = d["metrics"].get(metric)
            if not e:
                continue
            c = e["bootstrap_ci95"]
            lines.append(f"| {name} | {metric} | {e['median_a']:.2f} | {e['median_b']:.2f} | {e['median_diff_a_minus_b']:.2f} | [{c[0]:.2f}, {c[1]:.2f}] |")
    lines += ["", "### 每轮明细", ""]
    for arm, d in data["arms"].items():
        lines += [f"#### {ARM_LABEL.get(arm, arm)}", "", "| run | exit | 基线 | node1 | node2 | node3 | 逐节点峰值和 | 8 秒对齐峰值 | 增量 | 加载合计 GiB | gen 稳态中位 s | step 稳态中位 s |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in d["runs"]:
            lines.append(
                f"| {r['run']} | {r['exit_code']} | {fmt(r['baseline_sum_gib'],3)} | {fmt(r['node1_peak_gib'],3)} | {fmt(r['node2_peak_gib'],3)} | {fmt(r['node3_peak_gib'],3)} | {fmt(r['per_node_peak_sum_gib'],3)} | {fmt(r['coincident_peak_gib'],3)} | {fmt(r['peak_increment_gib'],3)} | {fmt(r['vllm_loading_sum_gib'])} | {fmt(r['gen_steady_median_s'])} | {fmt(r['step_steady_median_s'])} |"
            )
        lines.append("")
    args.output.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
