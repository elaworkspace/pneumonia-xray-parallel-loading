#!/usr/bin/env python3
"""Tabel 'Sebelum vs Sesudah optimasi' untuk laporan.
Pakai:  python compare_before_after.py --before results_before --after results_after
Kolom: Execution Time, Throughput, Peak RAM/RSS, Peak VRAM, Status (berhasil/gagal)."""
import argparse
from pathlib import Path

import pandas as pd


def load(d):
    df = pd.read_csv(Path(d) / "results.csv")
    df = df[df.stage == "train"].copy()
    if "status" not in df:
        df["status"] = "berhasil"
    return df


def agg(df):
    g = df.groupby(["method", "workers"])
    out = g.agg(time=("total_time_s", "median"), thr=("throughput_img_s", "median"),
                rss=("rss_tree_peak_mb", "median"), ramd=("ram_peak_delta_mb", "median"),
                vram=("gpu_mem_peak_mb", "median"), vram_t=("gpu_torch_peak_mb", "median"),
                gpu=("gpu_util_avg_pct", "median"), wait=("data_wait_pct", "median"),
                ok=("status", lambda x: (x == "berhasil").sum()), n=("status", "size"),
                tstd=("total_time_s", "std")).reset_index()
    out["status"] = out.apply(lambda r: "Berhasil" if r.ok == r.n else f"Gagal ({int(r.n - r.ok)}/{int(r.n)})", axis=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True); ap.add_argument("--after", required=True)
    ap.add_argument("--out", default="before_after")
    a = ap.parse_args()
    b, f = agg(load(a.before)), agg(load(a.after))
    m = b.merge(f, on=["method", "workers"], suffixes=("_b", "_a"))
    rows = []
    hdr = ["Konfigurasi", "Kondisi", "Execution Time (s)", "Throughput (img/s)", "Peak RAM/RSS (MB)",
           "RAM sistem Δ (MB)", "Peak VRAM device (MB)", "VRAM torch alloc (MB)", "GPU util (%)", "Data wait (%)", "Status"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for _, r in m.iterrows():
        name = f"{r.method} {int(r.workers)}"
        for tag, suf in [("Sebelum optimasi", "_b"), ("Sesudah optimasi", "_a")]:
            v = lambda k: r[k + suf]
            row = [name, tag, f"{v('time'):.1f} ± {v('tstd'):.1f}", f"{v('thr'):.1f}", f"{v('rss'):.0f}", f"{v('ramd'):.0f}",
                   f"{v('vram'):.0f}", f"{v('vram_t'):.0f}", f"{v('gpu'):.0f}", f"{v('wait'):.0f}", v("status")]
            rows.append(row); lines.append("| " + " | ".join(row) + " |")
        d_t = 100 * (r.time_a / r.time_b - 1)
        d_r = 100 * (r.rss_a / r.rss_b - 1)
        lines.append(f"| {name} | **Perubahan** | {d_t:+.1f}% | {100 * (r.thr_a / r.thr_b - 1):+.1f}% | {d_r:+.1f}% | - | - | - | - | - | - |")
    Path(a.out + ".md").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(rows, columns=hdr).to_csv(a.out + ".csv", index=False)
    print("\n".join(lines)); print(f"\nTersimpan: {a.out}.md / {a.out}.csv")
    print("Catatan: selisih < ~20-30% antar-run dapat berasal dari noise laptop (lihat std).")


if __name__ == "__main__":
    main()
