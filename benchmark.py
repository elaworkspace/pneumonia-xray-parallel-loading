#!/usr/bin/env python3
"""
GSLC 3 - Operating Systems: Pengaruh Multithreading & Multiprocessing
terhadap Performa Pipeline Deep Learning.

Kasus     : Deteksi Pneumonia dari Chest X-Ray (binary: NORMAL vs PNEUMONIA)
Dataset   : Kaggle "Chest X-Ray Images (Pneumonia)" - Paul Mooney
            https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
Model     : ResNet18 (transfer learning, ImageNet pretrained)
Skenario  : sequential | multithreading (custom ThreadPool loader) |
            multiprocessing (torch DataLoader num_workers=N)

Dua stage per konfigurasi:
  loader_only : hanya pipeline data (decode JPEG + resize + augment), tanpa model
                -> mengisolasi efek CPU/IO/OS
  train       : training end-to-end + evaluasi -> melihat dampak ke GPU idle

Struktur dataset yang diharapkan:
  chest_xray/train/{NORMAL,PNEUMONIA}/*.jpeg
  chest_xray/test/{NORMAL,PNEUMONIA}/*.jpeg

Contoh:
  python benchmark.py --data_root chest_xray --epochs 3 --repeats 3
  python benchmark.py --data_root chest_xray --max_train 800 --max_test 200 --epochs 1 --repeats 1   # smoke test
"""
import argparse, copy, json, multiprocessing as mp, os, platform, random, subprocess, sys, threading, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

try:
    import pynvml
    pynvml.nvmlInit()
    NVML = True
except Exception:
    NVML = False

CLASSES = ["NORMAL", "PNEUMONIA"]


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
def list_items(root, split, max_n=0, seed=42):
    items = []
    for y, c in enumerate(CLASSES):
        for p in sorted((Path(root) / split / c).glob("*")):
            if p.suffix.lower() in {".jpeg", ".jpg", ".png"}:
                items.append((str(p), y))
    if max_n and len(items) > max_n:
        random.Random(seed).shuffle(items)
        items = items[:max_n]
    return items


class CXRDataset(Dataset):
    """Pipeline sengaja 'realistis': baca file -> decode JPEG besar (~1500x2000) -> resize -> augment -> tensor."""

    def __init__(self, items, train, img_size):
        self.items = items
        norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        aug = [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10)] if train else []
        self.tf = transforms.Compose([transforms.Resize((img_size, img_size))] + aug +
                                     [transforms.ToTensor(), norm])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.tf(img), y


# ----------------------------------------------------------------------------
# Loader: multithreading (DataLoader PyTorch hanya mendukung process, jadi dibuat sendiri)
# ----------------------------------------------------------------------------
class ThreadedLoader:
    def __init__(self, ds, batch_size, shuffle, workers, prefetch=3, pin=False):
        self.ds, self.bs, self.shuffle = ds, batch_size, shuffle
        self.workers, self.prefetch, self.pin = workers, prefetch, pin

    def __len__(self):
        return (len(self.ds) + self.bs - 1) // self.bs

    def _collate(self, futs):
        xs, ys = zip(*[f.result() for f in futs])
        x, y = torch.stack(xs), torch.tensor(ys)
        return (x.pin_memory() if self.pin else x), y

    def __iter__(self):
        idx = list(range(len(self.ds)))
        if self.shuffle:
            random.shuffle(idx)
        batches = iter([idx[i:i + self.bs] for i in range(0, len(idx), self.bs)])
        q = deque()
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            def submit():
                b = next(batches, None)
                if b is not None:
                    q.append([ex.submit(self.ds.__getitem__, i) for i in b])
            for _ in range(self.prefetch):
                submit()
            while q:
                futs = q.popleft()
                submit()
                yield self._collate(futs)


def make_loader(ds, method, workers, args, shuffle):
    pin = args.pin and args.device == "cuda"
    if method == "sequential":
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=0, pin_memory=pin)
    if method == "multithreading":
        return ThreadedLoader(ds, args.batch_size, shuffle, workers, pin=pin)
    if method == "multiprocessing":
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=workers,
                          pin_memory=pin, prefetch_factor=2, persistent_workers=args.persistent)
    raise ValueError(method)


# ----------------------------------------------------------------------------
# Resource monitor (CPU, RAM, GPU, context switch, user/kernel/iowait time)
# ----------------------------------------------------------------------------
CPU_FIELDS = ["user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal"]


def _tot(t):
    return sum(getattr(t, k, 0) for k in CPU_FIELDS)


class Resources:
    def __init__(self, interval=0.5):
        self.interval = interval

    def _proc_cpu_secs(self):
        t = self.p.cpu_times()
        return t.user + t.system + getattr(t, "children_user", 0) + getattr(t, "children_system", 0)

    def start(self):
        self.p = psutil.Process()
        self.cpu, self.rss, self.ram, self.gu, self.gm = [], [], [], [], []
        self.s0, self.sw0 = psutil.cpu_times(), psutil.cpu_stats().ctx_switches
        self.pc0, self.c0 = self.p.num_ctx_switches(), self._proc_cpu_secs()
        self.ram0 = psutil.virtual_memory().used
        psutil.cpu_percent(None)
        self.t0 = time.perf_counter()
        self._ev = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        h = pynvml.nvmlDeviceGetHandleByIndex(0) if NVML else None
        while not self._ev.wait(self.interval):
            self.cpu.append(psutil.cpu_percent(None))
            r = 0
            try:
                for q in [self.p] + self.p.children(recursive=True):
                    try:
                        r += q.memory_info().rss  # RSS menghitung shared pages berulang -> lihat juga ram_peak_delta
                    except psutil.Error:
                        pass
            except psutil.Error:
                pass
            self.rss.append(r)
            self.ram.append(psutil.virtual_memory().used)
            if h:
                self.gu.append(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
                self.gm.append(pynvml.nvmlDeviceGetMemoryInfo(h).used)

    def stop(self):
        self._ev.set()
        self._th.join()
        wall = time.perf_counter() - self.t0
        s1, tot = psutil.cpu_times(), None
        tot = _tot(s1) - _tot(self.s0)
        pct = lambda k: 100 * (getattr(s1, k, 0) - getattr(self.s0, k, 0)) / tot if tot else 0.0
        pc1 = self.p.num_ctx_switches()
        mb = 1 / 2 ** 20
        out = dict(
            cpu_sys_avg_pct=float(np.mean(self.cpu)) if self.cpu else np.nan,
            cpu_sys_peak_pct=float(np.max(self.cpu)) if self.cpu else np.nan,
            cpu_proc_cores_avg=(self._proc_cpu_secs() - self.c0) / wall,  # rata2 core terpakai oleh proses (+child)
            cpu_cores_busy_est=(float(np.mean(self.cpu)) / 100 * psutil.cpu_count()) if self.cpu else np.nan,
            cpu_user_pct=pct("user"), cpu_kernel_pct=pct("system"), cpu_iowait_pct=pct("iowait"),
            ctx_switch_sys_per_s=((psutil.cpu_stats().ctx_switches - self.sw0) % 2 ** 32) / wall,
            ctx_vol_main=pc1.voluntary - self.pc0.voluntary,
            ctx_invol_main=pc1.involuntary - self.pc0.involuntary,
            rss_tree_peak_mb=max(self.rss) * mb if self.rss else np.nan,
            ram_peak_delta_mb=(max(self.ram) - self.ram0) * mb if self.ram else np.nan,
            gpu_util_avg_pct=float(np.mean(self.gu)) if self.gu else np.nan,
            gpu_util_peak_pct=float(np.max(self.gu)) if self.gu else np.nan,
            gpu_mem_peak_mb=max(self.gm) * mb if self.gm else np.nan,
        )
        return out


# ----------------------------------------------------------------------------
# System info (wajib di laporan)
# ----------------------------------------------------------------------------
def cpu_model():
    try:
        if platform.system() == "Linux":
            for l in open("/proc/cpuinfo"):
                if l.startswith("model name"):
                    return l.split(":", 1)[1].strip()
        if platform.system() == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if platform.system() == "Windows":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def cgroup_cpu_limit():
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()
        return "unlimited" if q == "max" else round(int(q) / int(p), 2)
    except Exception:
        return "n/a"


def storage_hint():
    try:
        if platform.system() == "Windows":
            return subprocess.check_output(
                ["powershell", "-NoProfile", "-Command",
                 "Get-PhysicalDisk | ForEach-Object {$_.FriendlyName + ' | ' + $_.MediaType}"],
                text=True, timeout=20).strip()
        return {d.name: ("HDD" if (d / "queue/rotational").read_text().strip() == "1" else "SSD/NVMe/virtual")
                for d in Path("/sys/block").iterdir() if (d / "queue/rotational").exists()}
    except Exception:
        return "n/a"


def system_info(args, n_train, n_test):
    gpu = "none"
    if torch.cuda.is_available():
        pr = torch.cuda.get_device_properties(0)
        gpu = f"{pr.name} ({pr.total_memory / 2**30:.1f} GB), CUDA {torch.version.cuda}"
    freq = psutil.cpu_freq()
    return {
        "CPU": cpu_model(),
        "CPU physical cores": psutil.cpu_count(logical=False),
        "CPU logical threads": psutil.cpu_count(logical=True),
        "CPU usable by process (affinity)": len(psutil.Process().cpu_affinity()) if hasattr(psutil.Process(), "cpu_affinity") else "n/a",
        "cgroup CPU quota (cores)": cgroup_cpu_limit(),
        "CPU max freq MHz": round(freq.max) if freq else "n/a",
        "RAM total GB": round(psutil.virtual_memory().total / 2**30, 1),
        "GPU": gpu,
        "Storage": storage_hint(),
        "Operating System": platform.platform(),
        "Kernel": platform.release(),
        "Python": sys.version.split()[0],
        "GIL enabled": getattr(sys, "_is_gil_enabled", lambda: True)(),
        "mp start method": mp.get_start_method(),
        "Framework": f"PyTorch {torch.__version__}",
        "Dataset size (train/test)": f"{n_train}/{n_test}",
        "Batch size": args.batch_size, "Epochs": args.epochs, "Image size": args.img_size,
        "torch intra-op threads (main)": torch.get_num_threads(), "persistent_workers": args.persistent,
        "Model": args.model, "AMP": args.device == "cuda", "pin_memory": args.pin,
    }


# ----------------------------------------------------------------------------
# Model, train, eval
# ----------------------------------------------------------------------------
def build_model(name):
    if name == "resnet18":
        try:
            m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        except Exception as e:
            print(f"[warn] pretrained weights gagal diunduh ({e}); pakai random init")
            m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 2)
        return m
    raise ValueError(name)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, ds, args):
    from sklearn.metrics import roc_auc_score
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=min(4, psutil.cpu_count()))
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        out = model(x.to(args.device))
        probs.append(torch.softmax(out.float(), 1)[:, 1].cpu()); ys.append(y)
    p, y = torch.cat(probs).numpy(), torch.cat(ys).numpy()
    pred = p >= 0.5
    tp, tn = ((pred == 1) & (y == 1)).sum(), ((pred == 0) & (y == 0)).sum()
    fp, fn = ((pred == 1) & (y == 0)).sum(), ((pred == 0) & (y == 1)).sum()
    return dict(test_acc=float((tp + tn) / len(y)), test_sensitivity=float(tp / max(tp + fn, 1)),
                test_specificity=float(tn / max(tn + fp, 1)), test_auc=float(roc_auc_score(y, p)))


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def run_loader_only(train_ds, method, workers, args):
    loader = make_loader(train_ds, method, workers, args, shuffle=True)
    res = Resources(); res.start()
    t0, n = time.perf_counter(), 0
    for _ in range(args.epochs):
        for x, y in loader:
            n += len(y)
    t = time.perf_counter() - t0
    return dict(total_time_s=t, avg_epoch_time_s=t / args.epochs, throughput_img_s=n / t, **res.stop())


def run_train(base_model, train_ds, test_ds, class_w, method, workers, args):
    dev = args.device
    seed_all(args.seed)
    model = copy.deepcopy(base_model).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    crit = nn.CrossEntropyLoss(weight=class_w.to(dev))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    loader = make_loader(train_ds, method, workers, args, shuffle=True)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()

    res = Resources(); res.start()
    t_start = time.perf_counter()
    epochs, wait_tot, comp_tot, n_tot = [], 0.0, 0.0, 0
    for ep in range(args.epochs):
        model.train()
        te = tp = time.perf_counter()
        wait = comp = 0.0; n = 0
        for x, y in loader:
            tg = time.perf_counter(); wait += tg - tp        # waktu menunggu data (GPU idle potensial)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                loss = crit(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sync(dev)
            tp = time.perf_counter(); comp += tp - tg
            n += len(y)
        et = time.perf_counter() - te
        epochs.append(dict(epoch=ep + 1, epoch_time_s=et, data_wait_s=wait, compute_s=comp, throughput_img_s=n / et))
        wait_tot += wait; comp_tot += comp; n_tot += n
    total = time.perf_counter() - t_start
    r = res.stop()
    metrics = evaluate(model, test_ds, args)  # di luar pengukuran waktu
    row = dict(total_time_s=total, avg_epoch_time_s=total / args.epochs, data_wait_s=wait_tot, compute_s=comp_tot,
               data_wait_pct=100 * wait_tot / total, throughput_img_s=n_tot / total,
               gpu_torch_peak_mb=torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else np.nan,
               final_train_loss=float(loss.item()), **r, **metrics)
    return row, epochs


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="chest_xray")
    ap.add_argument("--out", default="results")
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--thread_workers", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--proc_workers", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max_train", type=int, default=0, help="0 = semua data")
    ap.add_argument("--max_test", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--pin", action="store_true", help="aktifkan pin_memory")
    ap.add_argument("--no_warm_cache", action="store_true", help="jangan pemanasan page cache")
    ap.add_argument("--skip_loader", action="store_true")
    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--torch_threads", type=int, default=1,
                    help="torch intra-op threads di proses utama. 1 = baseline benar2 single-thread & adil "
                         "(DataLoader worker otomatis 1). 0 = default torch (ikut jumlah core)")
    ap.add_argument("--persistent", action="store_true", help="persistent_workers=True (hindari spawn ulang tiap epoch)")
    ap.add_argument("--only", nargs="+", default=None,
                    help="jalankan sebagian konfigurasi saja, mis: sequential multithreading:4 multiprocessing:2")
    args = ap.parse_args()
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    args.device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    tr_items = list_items(args.data_root, "train", args.max_train, args.seed)
    te_items = list_items(args.data_root, "test", args.max_test, args.seed)
    assert tr_items and te_items, f"Dataset tidak ditemukan di {args.data_root}"
    info = system_info(args, len(tr_items), len(te_items))
    (out / "system_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info, indent=2, default=str))

    train_ds, test_ds = CXRDataset(tr_items, True, args.img_size), CXRDataset(te_items, False, args.img_size)
    cnt = np.bincount([y for _, y in tr_items], minlength=2)
    class_w = torch.tensor(len(tr_items) / (2 * cnt), dtype=torch.float32)
    print("class counts (NORMAL, PNEUMONIA):", cnt.tolist(), "weights:", class_w.tolist())

    if not args.no_warm_cache:  # samakan kondisi page cache OS untuk semua konfigurasi
        t = time.perf_counter()
        for p, _ in tr_items + te_items:
            with open(p, "rb") as f:
                f.read()
        print(f"page cache warmed in {time.perf_counter() - t:.1f}s")

    base = build_model(args.model)
    if not args.skip_train:  # warm-up CUDA/cuDNN (tidak dicatat)
        warm_args = copy.copy(args); warm_args.epochs = 1
        small = CXRDataset(tr_items[:args.batch_size * 3], True, args.img_size)
        run_train(base, small, CXRDataset(te_items[:args.batch_size], False, args.img_size),
                  class_w, "sequential", 0, warm_args)

    configs = [("sequential", 0)] + [("multithreading", w) for w in args.thread_workers] \
              + [("multiprocessing", w) for w in args.proc_workers]
    if args.only:
        keep = {(t.split(":")[0], int(t.split(":")[1]) if ":" in t else 0) for t in args.only}
        configs = [c for c in configs if c in keep]
        assert configs, f"--only tidak cocok dengan konfigurasi apa pun: {args.only}"
    rows, ep_rows = [], []
    for rep in range(1, args.repeats + 1):
        order = configs[:]; random.Random(args.seed + rep).shuffle(order)  # acak urutan -> kurangi bias thermal/cache
        for method, w in order:
            base_row = dict(rep=rep, method=method, workers=w)
            if not args.skip_loader:
                print(f"[rep {rep}] loader_only {method} w={w}", flush=True)
                try:
                    rows.append(dict(base_row, stage="loader_only", status="berhasil", error="",
                                     **run_loader_only(train_ds, method, w, args)))
                except Exception as e:  # catat kegagalan, lanjutkan konfigurasi berikutnya
                    print(f"    [GAGAL] {type(e).__name__}: {e}", flush=True)
                    rows.append(dict(base_row, stage="loader_only", status="gagal", error=f"{type(e).__name__}: {e}"[:200]))
            if not args.skip_train:
                print(f"[rep {rep}] train       {method} w={w}", flush=True)
                try:
                    row, eps = run_train(base, train_ds, test_ds, class_w, method, w, args)
                    rows.append(dict(base_row, stage="train", status="berhasil", error="", **row))
                    ep_rows += [dict(base_row, **e) for e in eps]
                    print(f"    total={row['total_time_s']:.1f}s thr={row['throughput_img_s']:.1f} img/s "
                          f"wait={row['data_wait_pct']:.0f}% auc={row['test_auc']:.3f}", flush=True)
                except Exception as e:
                    print(f"    [GAGAL] {type(e).__name__}: {e}", flush=True)
                    rows.append(dict(base_row, stage="train", status="gagal", error=f"{type(e).__name__}: {e}"[:200]))
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
            pd.DataFrame(ep_rows).to_csv(out / "epochs.csv", index=False)
    print("Selesai ->", out.resolve())


if __name__ == "__main__":
    main()
