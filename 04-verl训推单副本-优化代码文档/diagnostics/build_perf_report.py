#!/usr/bin/env python3
"""Render results/PERF_MEMORY_3B_27B.md from the 5-run statistics."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fmt(v, nd=2):
    return "—" if v is None else f"{v:.{nd}f}"


def fmt_signed(v, nd=2):
    return "—" if v is None else f"{v:+.{nd}f}"


def fmt_ci(c, nd=2):
    if not c:
        return "—"
    return f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", type=Path, default=ROOT / "results/REVISION_5RUN_STATS.json")
    ap.add_argument("--tables", type=Path, default=ROOT / "results/REVISION_TABLES.md")
    ap.add_argument("--template", type=Path, default=ROOT / "diagnostics/PERF_MEMORY_3B_27B.template.md")
    ap.add_argument("--output", type=Path, default=ROOT / "results/PERF_MEMORY_3B_27B.md")
    args = ap.parse_args()
    stats = json.loads(args.stats.read_text())
    arms = stats["arms"]
    deltas = stats["deltas"]

    def am(arm, metric):
        return arms[arm]["metrics"].get(metric) or {}

    def med(arm, metric):
        return am(arm, metric).get("median")

    def ci(arm, metric):
        return fmt_ci(am(arm, metric).get("bootstrap_ci95"))

    def dm(name, metric):
        return deltas[name]["metrics"].get(metric) or {}

    def dmed(name, metric):
        return dm(name, metric).get("median_diff_a_minus_b")

    def dci(name, metric):
        return fmt_ci(dm(name, metric).get("bootstrap_ci95"))

    def pct(v, base):
        return f"{v / base * 100:+.1f}%" if v is not None and base else "—"

    # Summary table
    labels = {
        "3b_native_full": "3B native 正式（FULL_AND_PIECEWISE）",
        "3b_native_piecewise": "3B native + PIECEWISE（graph 对照）",
        "3b_native_aligned": "3B native aligned（PIECEWISE+contiguous+init=false+allocator=False）",
        "3b_shared": "3B shared 正式（PIECEWISE）",
        "27b_native": "27B native 正式（fused GDN）",
        "27b_native_gdn_triton": "27B native GDN triton（triton+projection_contiguous）",
        "27b_shared": "27B shared 正式（triton 常规 GDN + add_fp32 norm）",
    }
    summary = ["| 臂 | n | 8 秒对齐峰值中位数 GiB [95% CI] | 最小–最大 | 基线中位数 | 增量中位数 [95% CI] | vLLM 加载合计中位数 | 逐节点峰值和中位数 | 稳态 gen 中位数 s | 稳态 step 中位数 s |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ["3b_native_full", "3b_native_piecewise", "3b_native_aligned", "3b_shared", "27b_native", "27b_native_gdn_triton", "27b_shared"]:
        m = am(arm, "coincident_peak_gib")
        inc = am(arm, "peak_increment_gib")
        gen = am(arm, "gen_steady_median_s")
        step = am(arm, "step_steady_median_s")
        summary.append(
            f"| {labels[arm]} | {arms[arm]['n_runs']} | {fmt(m.get('median'))} {fmt_ci(m.get('bootstrap_ci95'))} | "
            f"{fmt(m.get('min'))}–{fmt(m.get('max'))} | {fmt(med(arm,'baseline_sum_gib'))} | "
            f"{fmt(inc.get('median'))} {fmt_ci(inc.get('bootstrap_ci95'))} | {fmt(med(arm,'vllm_loading_sum_gib'))} | "
            f"{fmt(med(arm,'per_node_peak_sum_gib'))} | {fmt(gen.get('median'))} {fmt_ci(gen.get('bootstrap_ci95'))} | "
            f"{fmt(step.get('median'))} {fmt_ci(step.get('bootstrap_ci95'))} |"
        )
    summary_table = "\n".join(summary)

    b3_native_peak = med("3b_native_full", "coincident_peak_gib")
    b3_shared_peak = med("3b_shared", "coincident_peak_gib")
    b3_native_loading = med("3b_native_full", "vllm_loading_sum_gib")
    b3_shared_loading = med("3b_shared", "vllm_loading_sum_gib")
    b3_shared_native = dmed("3b_shared_vs_native_full", "coincident_peak_gib")
    b3_shared_native_inc = dmed("3b_shared_vs_native_full", "peak_increment_gib")
    b3_piecewise_native = dmed("3b_native_piecewise_vs_native_full", "coincident_peak_gib")
    b3_aligned_shared = dmed("3b_native_aligned_vs_shared", "coincident_peak_gib")
    b27_native_peak = med("27b_native", "coincident_peak_gib")
    b27_shared_peak = med("27b_shared", "coincident_peak_gib")
    b27_native_loading = med("27b_native", "vllm_loading_sum_gib")
    b27_shared_loading = med("27b_shared", "vllm_loading_sum_gib")
    b27_shared_native = dmed("27b_shared_vs_native", "coincident_peak_gib")
    b27_shared_native_inc = dmed("27b_shared_vs_native", "peak_increment_gib")
    b27_gdn_native = dmed("27b_native_gdn_triton_vs_native", "coincident_peak_gib")
    b27_gdn_shared = dmed("27b_native_gdn_triton_vs_shared", "coincident_peak_gib")
    b27_loading_drop = b27_native_loading - b27_shared_loading
    b27_total_drop = b27_native_peak - b27_shared_peak
    b27_residual = b27_total_drop - b27_loading_drop

    vals = {
        "summary_table": summary_table,
        "tables": args.tables.read_text().strip(),
        "b3_native_peak": fmt(b3_native_peak),
        "b3_shared_peak": fmt(b3_shared_peak),
        "b3_shared_minus_native_peak": fmt_signed(b3_shared_native),
        "b3_shared_minus_native_peak_ci": dci("3b_shared_vs_native_full", "coincident_peak_gib"),
        "b3_shared_minus_native_pct": pct(b3_shared_native, b3_native_peak),
        "b3_native_inc": fmt(med("3b_native_full", "peak_increment_gib")),
        "b3_shared_inc": fmt(med("3b_shared", "peak_increment_gib")),
        "b3_shared_minus_native_inc": fmt_signed(b3_shared_native_inc),
        "b3_shared_minus_native_inc_pct": pct(b3_shared_native_inc, med("3b_native_full", "peak_increment_gib")),
        "b3_native_loading": fmt(b3_native_loading),
        "b3_shared_loading": fmt(b3_shared_loading),
        "b3_loading_drop": fmt(b3_native_loading - b3_shared_loading),
        "b3_piecewise_peak": fmt(med("3b_native_piecewise", "coincident_peak_gib")),
        "b3_piecewise_minus_native_peak": fmt_signed(b3_piecewise_native),
        "b3_piecewise_minus_native_pct": pct(b3_piecewise_native, b3_native_peak),
        "b3_piecewise_minus_native_peak_ci": dci("3b_native_piecewise_vs_native_full", "coincident_peak_gib"),
        "b3_aligned_peak": fmt(med("3b_native_aligned", "coincident_peak_gib")),
        "b3_aligned_minus_shared_peak": fmt_signed(b3_aligned_shared),
        "b3_aligned_minus_shared_pct": pct(b3_aligned_shared, b3_shared_peak),
        "b3_aligned_minus_shared_peak_ci": dci("3b_native_aligned_vs_shared", "coincident_peak_gib"),
        "b3_aligned_loading": fmt(med("3b_native_aligned", "vllm_loading_sum_gib")),
        "b27_native_peak": fmt(b27_native_peak),
        "b27_shared_peak": fmt(b27_shared_peak),
        "b27_shared_minus_native_peak": fmt_signed(b27_shared_native),
        "b27_shared_minus_native_peak_ci": dci("27b_shared_vs_native", "coincident_peak_gib"),
        "b27_shared_minus_native_pct": pct(b27_shared_native, b27_native_peak),
        "b27_native_inc": fmt(med("27b_native", "peak_increment_gib")),
        "b27_shared_inc": fmt(med("27b_shared", "peak_increment_gib")),
        "b27_shared_minus_native_inc": fmt_signed(b27_shared_native_inc),
        "b27_shared_minus_native_inc_pct": pct(b27_shared_native_inc, med("27b_native", "peak_increment_gib")),
        "b27_native_loading": fmt(b27_native_loading),
        "b27_shared_loading": fmt(b27_shared_loading),
        "b27_loading_drop": fmt(b27_loading_drop),
        "b27_residual": fmt(b27_residual),
        "b27_gdn_peak": fmt(med("27b_native_gdn_triton", "coincident_peak_gib")),
        "b27_gdn_minus_native_peak": fmt_signed(b27_gdn_native),
        "b27_gdn_minus_native_peak_ci": dci("27b_native_gdn_triton_vs_native", "coincident_peak_gib"),
        "b27_gdn_minus_shared_peak": fmt_signed(b27_gdn_shared),
        "b27_gdn_minus_shared_peak_ci": dci("27b_native_gdn_triton_vs_shared", "coincident_peak_gib"),
        "b3_gen_native": fmt(med("3b_native_full", "gen_steady_median_s")),
        "b3_gen_piecewise": fmt(med("3b_native_piecewise", "gen_steady_median_s")),
        "b3_gen_aligned": fmt(med("3b_native_aligned", "gen_steady_median_s")),
        "b3_gen_shared": fmt(med("3b_shared", "gen_steady_median_s")),
        "b3_step_native": fmt(med("3b_native_full", "step_steady_median_s")),
        "b3_step_piecewise": fmt(med("3b_native_piecewise", "step_steady_median_s")),
        "b3_step_aligned": fmt(med("3b_native_aligned", "step_steady_median_s")),
        "b3_step_shared": fmt(med("3b_shared", "step_steady_median_s")),
        "b27_gen_native": fmt(med("27b_native", "gen_steady_median_s")),
        "b27_gen_gdn": fmt(med("27b_native_gdn_triton", "gen_steady_median_s")),
        "b27_gen_shared": fmt(med("27b_shared", "gen_steady_median_s")),
        "b27_step_native": fmt(med("27b_native", "step_steady_median_s")),
        "b27_step_gdn": fmt(med("27b_native_gdn_triton", "step_steady_median_s")),
        "b27_step_shared": fmt(med("27b_shared", "step_steady_median_s")),
    }
    text = args.template.read_text()
    for k, v in vals.items():
        text = text.replace("{{" + k + "}}", str(v))
    leftover = re.findall(r"\{\{[^}]+\}\}", text)
    if leftover:
        raise SystemExit(f"unreplaced placeholders: {sorted(set(leftover))}")
    args.output.write_text(text)
    print(f"wrote {args.output} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
