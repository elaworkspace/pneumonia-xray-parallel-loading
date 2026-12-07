#!/usr/bin/env python3
"""Mengolah gpu_results/scenarios.csv + tasks.csv -> tabel markdown + grafik.
Pakai:  python analyze_gpu.py --results gpu_results
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STRAT_ORDER = ["sequential", "threads", "threads_prio", "processes", "processes_prio"]


def fmt(v, d=2):
    return "-" if pd.isna(v) else (f"{v:.{d}f}" if isinstance(v, (int, float, np.floating)) else str(v))


def md_table(df, cols, names, digits=None):
    digits = digits or {}
    lines = ["| " + " | ".join(names[c] for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c], digits.get(c, 2)) for c in cols) + " |")
    return "\n".join(lines)


def med_std(df, keys, cols):
    g = df.groupby(keys)[cols]
    m, s = g.median(), g.std().add_suffix("_std")
    return pd.concat([m, s], axis=1).reset_index()


def bar_err(ax, x, y, e, label, off=0.0, w=0.38):
    ax.bar(np.arange(len(x)) + off, y, w, yerr=e, capsize=3, label=label)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="gpu_results")
    d = Path(ap.parse_args().results)
    sc, tk = pd.read_csv(d / "scenarios.csv"), pd.read_csv(d / "tasks.csv")
    md = []

    # ---- suite: strategies ----
    s = sc[sc.suite == "strategies"]
    if len(s):
        cols = ["makespan_s", "throughput_img_s", "urgent_latency_s", "urgent_ttfr_s", "urgent_startup_s",
                "batch_latency_mean_s", "vram_peak_delta_mb", "torch_alloc_peak_mb", "vram_end_delta_mb",
                "gpu_util_avg_pct", "cpu_sys_avg_pct", "n_failed"]
        cols = [c for c in cols if c in s]
        t = med_std(s, ["strategy"], cols)
        t["o"] = t.strategy.map({k: i for i, k in enumerate(STRAT_ORDER)}); t = t.sort_values("o")
        t.to_csv(d / "summary_strategies.csv", index=False)
        names = dict(strategy="Strategy", makespan_s="Makespan (s)", throughput_img_s="Throughput (img/s)",
                     urgent_latency_s="URGENT latency (s)", urgent_ttfr_s="URGENT 1st result (s)",
                     urgent_startup_s="URGENT startup (s)", batch_latency_mean_s="BATCH latency mean (s)",
                     vram_peak_delta_mb="VRAM peak Δ device (MB)", torch_alloc_peak_mb="torch alloc peak (MB)",
                     vram_end_delta_mb="VRAM after done Δ (MB)", gpu_util_avg_pct="GPU util (%)",
                     cpu_sys_avg_pct="CPU (%)", n_failed="Failed tasks")
        md += ["\n### Tabel S: perbandingan strategi (median antar repetisi)\n", md_table(t, ["strategy"] + cols, names)]

        x = list(t.strategy)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        bar_err(ax, x, t.urgent_latency_s, t.get("urgent_latency_s_std"), "URGENT (task prioritas)", -0.2, 0.38)
        bar_err(ax, x, t.batch_latency_mean_s, t.get("batch_latency_mean_s_std"), "BATCH (rata-rata)", 0.2, 0.38)
        ax.set_xticks(range(len(x))); ax.set_xticklabels(x, rotation=20); ax.set_ylabel("Latency sejak task tiba (s)")
        ax.set_title("Latency task URGENT vs BATCH per strategi"); ax.legend(); ax.grid(axis="y", alpha=.3)
        fig.tight_layout(); fig.savefig(d / "fig_gpu_urgent_latency.png", dpi=150); plt.close(fig)

        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        bar_err(axs[0], x, t.makespan_s, t.get("makespan_s_std"), "makespan", 0, 0.6)
        axs[0].set_title("Makespan (waktu semua task selesai)"); axs[0].set_ylabel("detik")
        bar_err(axs[1], x, t.throughput_img_s, t.get("throughput_img_s_std"), "throughput", 0, 0.6)
        axs[1].set_title("Throughput total"); axs[1].set_ylabel("images/s")
        for a in axs:
            a.set_xticks(range(len(x))); a.set_xticklabels(x, rotation=20); a.grid(axis="y", alpha=.3)
        fig.tight_layout(); fig.savefig(d / "fig_gpu_makespan_throughput.png", dpi=150); plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        bar_err(ax, x, t.vram_peak_delta_mb, t.get("vram_peak_delta_mb_std"), "VRAM puncak device (nvidia-smi/NVML Δ)", -0.2)
        bar_err(ax, x, t.torch_alloc_peak_mb, t.get("torch_alloc_peak_mb_std"), "torch.cuda.max_memory_allocated", 0.2)
        ax.set_xticks(range(len(x))); ax.set_xticklabels(x, rotation=20); ax.set_ylabel("MB")
        ax.set_title("Pemakaian VRAM per strategi"); ax.legend(); ax.grid(axis="y", alpha=.3)
        fig.tight_layout(); fig.savefig(d / "fig_gpu_vram.png", dpi=150); plt.close(fig)

        # Gantt (repetisi pertama)
        tt = tk[(tk.suite == "strategies") & (tk.rep == tk.rep.min())]
        fig, axs = plt.subplots(len(x), 1, figsize=(9, 1.6 * len(x) + 1), sharex=True)
        axs = np.atleast_1d(axs)
        for ax, st in zip(axs, x):
            q = tt[tt.strategy == st].sort_values("task")
            for i, (_, r) in enumerate(q.iterrows()):
                col = "tab:red" if r.prio == 0 else "tab:blue"
                ax.barh(i, r.end_s - r.start_s, left=r.start_s, color=col, alpha=.8)
                ax.plot([r.arrival_s], [i], "k|", ms=12)
            ax.set_yticks(range(len(q))); ax.set_yticklabels(q.task, fontsize=7); ax.set_ylabel(st, rotation=0, ha="right", fontsize=8)
            ax.grid(axis="x", alpha=.3)
        axs[-1].set_xlabel("Waktu sejak t0 (s)  |  batang = start→end, tanda | = waktu tiba")
        fig.suptitle("Timeline eksekusi task per strategi (merah = URGENT, biru = BATCH)", fontsize=10)
        fig.tight_layout(); fig.savefig(d / "fig_gpu_gantt.png", dpi=150); plt.close(fig)

    # ---- suite: optimize ----
    o = sc[sc.suite == "optimize"]
    if len(o):
        cols = ["makespan_s", "throughput_img_s", "rss_tree_peak_mb", "vram_peak_delta_mb", "torch_alloc_peak_mb",
                "torch_reserved_peak_mb", "vram_end_delta_mb", "computed_total", "n_failed"]
        cols = [c for c in cols if c in o]
        t = med_std(o, ["name"], cols).sort_values("name")
        b = t.iloc[0]
        t["vram_reduction_pct"] = 100 * (1 - t.vram_peak_delta_mb / b.vram_peak_delta_mb)
        t["speedup"] = b.makespan_s / t.makespan_s
        t.to_csv(d / "summary_optimize.csv", index=False)
        names = dict(name="Step (kumulatif)", makespan_s="Makespan (s)", throughput_img_s="Throughput (img/s)",
                     vram_peak_delta_mb="VRAM peak Δ (MB)", torch_alloc_peak_mb="alloc peak (MB)",
                     torch_reserved_peak_mb="reserved peak (MB)", rss_tree_peak_mb="Peak RSS (MB)", n_failed="Task gagal",
                     vram_end_delta_mb="VRAM after done Δ (MB)",
                     computed_total="Citra dihitung", vram_reduction_pct="Δ VRAM vs opt0 (%)", speedup="Speedup vs opt0")
        md += ["\n### Tabel O: tangga optimasi VRAM\n",
               md_table(t, ["name"] + cols + ["vram_reduction_pct", "speedup"], names, {"computed_total": 0, "n_failed": 0})]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        lab = [n.split("_", 1)[0] for n in t.name]
        ax.bar(lab, t.vram_peak_delta_mb, color="tab:blue", label="VRAM puncak device Δ (MB)")
        ax.set_ylabel("MB"); ax2 = ax.twinx()
        ax2.plot(lab, t.makespan_s, "o-", color="tab:red", label="makespan (s)"); ax2.set_ylabel("detik")
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right"); ax.set_title("Dampak optimasi kumulatif terhadap VRAM dan waktu")
        fig.tight_layout(); fig.savefig(d / "fig_gpu_opt.png", dpi=150); plt.close(fig)

    # ---- suite: faults ----
    ft = tk[(tk.suite == "faults") & (tk.rep == tk.rep.min())]
    if len(ft):
        cols = ["strategy", "task", "status", "images_ok", "images_skipped", "skipped_batches", "oom_events",
                "cpu_fallback_batches", "final_batch_size", "error"]
        names = dict(strategy="Strategy", task="Task", status="Status", images_ok="Citra OK", images_skipped="Citra skip",
                     skipped_batches="Batch skip", oom_events="OOM", cpu_fallback_batches="Fallback CPU (batch)",
                     final_batch_size="Batch akhir", error="Error flag")
        md += ["\n### Tabel F: failure handling (injeksi kegagalan)\n",
               md_table(ft.sort_values(["strategy", "task"]), cols, names, {c: 0 for c in cols[3:9]})]

    (d / "tables_gpu.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md)); print("\nFigures ->", d, "fig_gpu_*.png")


if __name__ == "__main__":
    main()
