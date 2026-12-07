#!/usr/bin/env python3
"""Mengolah results/results.csv -> tabel ringkasan, speedup, grafik, dan indikasi bottleneck.
Pakai:  python analyze.py --results results
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def summarize(df):
    metrics = [c for c in df.columns if c not in ("rep", "stage", "method", "workers")
               and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(["method", "workers"])[metrics]
    s = pd.concat([g.median(), g.std().add_suffix("_std")], axis=1).reset_index()
    seq = s.loc[s.method == "sequential", "total_time_s"]
    if len(seq):
        s["speedup"] = seq.iloc[0] / s["total_time_s"]
        s["efficiency_pct"] = np.where(s.workers > 0, 100 * s["speedup"] / s.workers.replace(0, np.nan), np.nan)
    order = {"sequential": 0, "multithreading": 1, "multiprocessing": 2}
    return s.sort_values(by=["method", "workers"], key=lambda c: c.map(order) if c.name == "method" else c)


def md_table(s, cols, names):
    cols = [c for c in cols if c in s.columns]
    lines = ["| " + " | ".join(names[c] for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in s.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(str(v) if isinstance(v, str) else ("-" if pd.isna(v) else
                         f"{v:.0f}" if c in ("workers",) else f"{v:.2f}"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def line_plot(s, ycol, ylabel, title, path, ideal=False):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m, fmt in [("multithreading", "o-"), ("multiprocessing", "s-")]:
        d = s[s.method == m].sort_values("workers")
        if len(d):
            ax.errorbar(d.workers, d[ycol], yerr=d.get(ycol + "_std"), fmt=fmt, capsize=3, label=m)
    seq = s[s.method == "sequential"]
    if len(seq):
        ax.axhline(seq[ycol].iloc[0], ls="--", color="gray", label="sequential (0 worker)")
    if ideal:
        ws = sorted(s[s.workers > 0].workers.unique())
        ax.plot(ws, ws, ":", color="black", label="ideal linear")
    ax.set_xlabel("Number of workers"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def stacked_wait_compute(s, path):
    s = s.copy(); s["label"] = s.method.map({"sequential": "seq", "multithreading": "thread", "multiprocessing": "proc"}) + "-" + s.workers.astype(int).astype(str)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(s.label, s.compute_s, label="compute (GPU/model)")
    ax.bar(s.label, s.data_wait_s, bottom=s.compute_s, label="waiting for data (GPU idle)")
    ax.set_ylabel("Seconds (total training)"); ax.set_title("Compute vs data-wait time per config")
    ax.legend(); plt.xticks(rotation=45); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def usage_plot(s, path):
    s = s.copy(); s["label"] = s.method.map({"sequential": "seq", "multithreading": "thread", "multiprocessing": "proc"}) + "-" + s.workers.astype(int).astype(str)
    fig, ax = plt.subplots(figsize=(9, 4.5)); x = np.arange(len(s)); w = .27
    ax.bar(x - w, s.cpu_sys_avg_pct, w, label="CPU system avg %")
    if s.gpu_util_avg_pct.notna().any():
        ax.bar(x, s.gpu_util_avg_pct, w, label="GPU util avg %")
    ax.bar(x + w, s.cpu_kernel_pct, w, label="CPU kernel-time %")
    ax.set_xticks(x); ax.set_xticklabels(s.label, rotation=45); ax.set_ylabel("%")
    ax.set_title("CPU / GPU utilisation"); ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _lab(s):
    s = s.copy()
    s["label"] = s.method.map({"sequential": "seq", "multithreading": "thread", "multiprocessing": "proc"}) + "-" + s.workers.astype(int).astype(str)
    return s


def mem_bars(s, c1, l1, c2, l2, title, ylabel, path):
    s = _lab(s); x = np.arange(len(s)); w = .38
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - w / 2, s[c1], w, label=l1)
    ax.bar(x + w / 2, s[c2], w, label=l2)
    ax.set_xticks(x); ax.set_xticklabels(s.label, rotation=45); ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(s[c1].max(), s[c2].max()) * 1.25)
    ax.set_title(title); ax.grid(axis="y", alpha=.3); ax.legend(ncol=2, loc="upper center")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def amdahl_p(speedup, n):
    return (1 - 1 / speedup) / (1 - 1 / n) if n > 1 and speedup > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results")
    a = ap.parse_args(); d = Path(a.results)
    df = pd.read_csv(d / "results.csv")
    names = dict(method="Method", workers="Workers", avg_epoch_time_s="Time/Epoch (s)", total_time_s="Total Time (s)",
                 data_wait_pct="Data wait %", cpu_sys_avg_pct="CPU Usage %", gpu_util_avg_pct="GPU Usage %", gpu_mem_peak_mb="VRAM device peak (MB)", gpu_torch_peak_mb="VRAM torch alloc (MB)",
                 throughput_img_s="Throughput (img/s)", speedup="Speedup", efficiency_pct="Efficiency %",
                 ram_peak_delta_mb="RAM peak Δ (MB)", rss_tree_peak_mb="RSS tree (MB)",
                 cpu_kernel_pct="Kernel %", cpu_iowait_pct="IOwait %", ctx_switch_sys_per_s="Ctx-switch/s",
                 cpu_proc_cores_avg="Cores used (proc)", cpu_cores_busy_est="Cores busy (sys est)", test_auc="AUC", test_sensitivity="Sensitivity",
                 test_specificity="Specificity", test_acc="Acc")
    md = []
    for stage in ["train", "loader_only"]:
        sd = df[df.stage == stage]
        if sd.empty:
            continue
        s = summarize(sd); s.to_csv(d / f"summary_{stage}.csv", index=False)
        line_plot(s, "total_time_s", "Total time (s)", f"Execution Time vs Number of Workers [{stage}]",
                  d / f"fig_{stage}_time.png")
        line_plot(s, "throughput_img_s", "Images / second", f"Throughput vs Number of Workers [{stage}]",
                  d / f"fig_{stage}_throughput.png")
        line_plot(s, "speedup", "Speedup (T_seq / T_par)", f"Speedup vs Number of Workers [{stage}]",
                  d / f"fig_{stage}_speedup.png", ideal=True)
        cols = ["method", "workers", "avg_epoch_time_s", "total_time_s", "cpu_sys_avg_pct", "gpu_util_avg_pct",
                "throughput_img_s", "speedup", "efficiency_pct", "data_wait_pct", "ram_peak_delta_mb",
                "rss_tree_peak_mb", "gpu_mem_peak_mb", "gpu_torch_peak_mb", "cpu_kernel_pct", "cpu_iowait_pct", "ctx_switch_sys_per_s", "cpu_proc_cores_avg", "cpu_cores_busy_est"]
        if stage == "train":
            stacked_wait_compute(s, d / "fig_train_wait_vs_compute.png")
            usage_plot(s, d / "fig_train_cpu_gpu_usage.png")
            if "gpu_util_avg_pct" in s and s.gpu_util_avg_pct.notna().any():
                line_plot(s, "gpu_util_avg_pct", "GPU utilization (%)", "GPU Utilization vs Number of Workers",
                          d / "fig_train_gpu_util.png")
            if "rss_tree_peak_mb" in s:
                mem_bars(s, "rss_tree_peak_mb", "RSS total proses (MB)", "ram_peak_delta_mb", "RAM sistem peak Δ (MB)",
                         "Penggunaan RAM per konfigurasi", "MB", d / "fig_train_ram.png")
            if "gpu_mem_peak_mb" in s and s.gpu_mem_peak_mb.notna().any():
                mem_bars(s, "gpu_mem_peak_mb", "VRAM terpakai device (NVML, MB)", "gpu_torch_peak_mb",
                         "torch max_memory_allocated (MB)", "Peak VRAM per konfigurasi", "MB", d / "fig_train_vram.png")
            cols += ["test_auc", "test_sensitivity", "test_specificity", "test_acc"]
        md += [f"\n### Stage: {stage}\n", md_table(s, cols, names)]

        best = s.loc[s.total_time_s.idxmin()]
        print(f"\n=== [{stage}] ===")
        print(f"Konfigurasi tercepat: {best.method} w={int(best.workers)}  "
              f"T={best.total_time_s:.1f}s  speedup={best.get('speedup', np.nan):.2f}x")
        for m in ["multithreading", "multiprocessing"]:
            sm = s[s.method == m]
            if len(sm):
                b = sm.loc[sm.total_time_s.idxmin()]
                print(f"  terbaik {m}: w={int(b.workers)} speedup={b.speedup:.2f}x "
                      f"efisiensi={b.efficiency_pct:.0f}%  Amdahl p≈{amdahl_p(b.speedup, b.workers):.2f}")
        if stage == "train":
            sq = s[s.method == "sequential"]
            if len(sq):
                w = sq.data_wait_pct.iloc[0]
                print(f"  sequential: data-wait {w:.0f}% waktu training -> "
                      f"{'INPUT-BOUND (GPU menunggu CPU/IO)' if w > 30 else 'cenderung COMPUTE-BOUND'}")
            print(f"  data-wait pada konfigurasi tercepat: {best.data_wait_pct:.0f}%")
    (d / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print("\nTabel markdown ->", d / "tables.md", "| grafik ->", d / "fig_*.png")


if __name__ == "__main__":
    main()
