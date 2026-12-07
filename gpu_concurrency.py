#!/usr/bin/env python3
"""
Case Study OS: Concurrent & Parallel AI Workloads pada satu GPU
Topik OS: Concurrency (didukung Scheduling & Memory Management)

Skenario  : Inference deteksi pneumonia (ResNet18, Chest X-Ray) di ruang radiologi.
            1 task URGENT (IGD, latency-critical) + N task BATCH (screening massal)
            berbagi SATU GPU.

Strategi  : sequential      - satu per satu, FIFO (baseline)
            threads         - 1 thread/task, 1 CUDA context, CUDA stream per task (urgent = high priority)
            threads_prio    - threads + PriorityGate (semaphore berprioritas, + aging opsional)
            processes       - 1 proses/task (CUDA context sendiri), prioritas OS (nice / priority class)
            processes_prio  - processes + admission control berprioritas di parent (maks proc_slots proses)

Suite     : strategies | optimize | faults | all
            optimize : tangga optimasi VRAM (batch, AMP, share model, inference_mode, dedup, empty_cache)
            faults   : injeksi kegagalan (input rusak, CUDA OOM sungguhan, error fatal) + failure handling

Mekanisme : queue.Queue (hasil), threading.Lock (cache bersama), PriorityGate (semaphore berprioritas),
            adaptive batch + CPU fallback saat OOM, status/error-flag per task.

Pakai     : python gpu_concurrency.py --suite all --data_root chest_xray --repeats 3
            python gpu_concurrency.py --suite strategies --repeats 1 --images_batch 512      # smoke test
"""
import argparse, collections, contextlib, copy, gc, heapq, json, math, multiprocessing as mp, os
import platform, queue, random, subprocess, sys, tempfile, threading, time
from pathlib import Path

import numpy as np
import psutil

try:
    import torch
    import torchvision.models as tvm
except ImportError:  # modul tetap bisa di-import (mis. untuk uji plumbing tanpa torch)
    torch, tvm = None, None

try:
    import pynvml
    pynvml.nvmlInit()
    NVML = True
except Exception:
    NVML = False

MB = 2 ** 20
IMG = 224
OOM = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", RuntimeError)
RANK = {"ok": 0, "degraded": 1, "fallback_cpu": 2, "failed": 3}


# ----------------------------------------------------------------------------
# Data: cache citra ter-preprocess (uint8) -> np.load(mmap) => dibagi lewat page cache OS
# ----------------------------------------------------------------------------
def prepare_cache(data_root, n, out_dir, synthetic=False, seed=42):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    real, syn = out / f"cxr_real_{n}.npy", out / f"cxr_syn_{n}.npy"
    if not synthetic and real.exists():
        return str(real)
    if not synthetic:
        from PIL import Image
        paths = []
        for c in ["NORMAL", "PNEUMONIA"]:
            paths += sorted((Path(data_root) / "test" / c).glob("*.jp*g"))[: n // 2]
        if paths:
            arr = np.stack([np.asarray(Image.open(p).convert("RGB").resize((IMG, IMG))) for p in paths])
            np.save(real, arr)
            print(f"[data] cache {real} {arr.shape}")
            return str(real)
        print("[warn] dataset tidak ditemukan -> data sintetis (hasil sistem tetap valid, akurasi tidak bermakna)")
    if not syn.exists():
        np.save(syn, np.random.default_rng(seed).integers(0, 256, (n, IMG, IMG, 3), dtype=np.uint8))
    return str(syn)


def build_specs(cfg):
    specs = [dict(name="URGENT", prio=0, n_images=cfg["images_urgent"], arrival=cfg["urgent_delay"],
                  fault=None, os_prio="high")]
    for i in range(cfg["n_batch"]):
        specs.append(dict(name=f"BATCH{i + 1}", prio=1, n_images=cfg["images_batch"], arrival=0.0,
                          fault=None, os_prio="low"))
    if cfg["inject_faults"]:
        for i, fl in enumerate(["corrupt", "oom", "fatal"][: cfg["n_batch"]]):
            specs[1 + i]["fault"] = fl
    return specs


# ----------------------------------------------------------------------------
# Sinkronisasi: semaphore berprioritas (+aging) = penjadwal kooperatif di level aplikasi
# ----------------------------------------------------------------------------
class PriorityGate:
    """Counting semaphore dengan antrean berprioritas. Angka prioritas lebih kecil = lebih penting.
    aging > 0: prioritas efektif = prio - aging * lama_menunggu (mencegah starvation)."""

    def __init__(self, slots=1, aging=0.0):
        self.cv, self.free, self.aging = threading.Condition(), slots, aging
        self.waiters, self.granted, self._id = [], set(), 0

    def _dispatch(self):  # dipanggil saat memegang self.cv
        now = time.perf_counter()
        while self.free > 0 and self.waiters:
            best = min(self.waiters, key=lambda w: (w[1] - self.aging * (now - w[2]), w[0]))
            self.waiters.remove(best); self.granted.add(best[0]); self.free -= 1
        self.cv.notify_all()

    @contextlib.contextmanager
    def slot(self, prio):
        with self.cv:
            self._id += 1; me = self._id
            self.waiters.append((me, prio, time.perf_counter()))
            self._dispatch()
            while me not in self.granted:
                self.cv.wait()
            self.granted.discard(me)
        try:
            yield
        finally:  # selalu dilepas, termasuk saat OOM / exception -> tidak ada deadlock
            with self.cv:
                self.free += 1
                self._dispatch()


# ----------------------------------------------------------------------------
# Monitor VRAM (NVML / nvidia-smi) + CPU
# ----------------------------------------------------------------------------
class GpuMonitor:
    def __init__(self, interval=0.2, gpu=0):
        self.interval, self.gpu = interval, gpu

    def _read(self):
        if NVML:
            h = pynvml.nvmlDeviceGetHandleByIndex(self.gpu)
            return pynvml.nvmlDeviceGetMemoryInfo(h).used / MB, float(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                                       "--format=csv,noheader,nounits", "-i", str(self.gpu)], text=True, timeout=5)
        m, u = [float(x) for x in out.strip().split(",")]
        return m, u

    def start(self):
        self.mem, self.util, self.cpu, self.rss, self.ram = [], [], [], [], []
        self.ram0 = psutil.virtual_memory().used
        self.proc = psutil.Process()
        try:
            self.base, _ = self._read(); self.ok = True
        except Exception:
            self.base, self.ok = 0.0, False
        psutil.cpu_percent(None)
        self._ev = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True); self._th.start()

    def _run(self):
        while not self._ev.wait(self.interval):
            self.cpu.append(psutil.cpu_percent(None))
            r = 0
            try:
                for q in [self.proc] + self.proc.children(recursive=True):
                    try:
                        r += q.memory_info().rss
                    except psutil.Error:
                        pass
            except psutil.Error:
                pass
            self.rss.append(r); self.ram.append(psutil.virtual_memory().used)
            if self.ok:
                try:
                    m, u = self._read(); self.mem.append(m); self.util.append(u)
                except Exception:
                    pass

    def stop(self):
        self._ev.set(); self._th.join()
        nan = float("nan")
        host = dict(rss_tree_peak_mb=max(self.rss) / MB if self.rss else nan,
                    ram_peak_delta_mb=(max(self.ram) - self.ram0) / MB if self.ram else nan)
        if not (self.ok and self.mem):
            return dict(vram_base_mb=nan, vram_peak_abs_mb=nan, vram_peak_delta_mb=nan, vram_end_delta_mb=nan,
                        gpu_util_avg_pct=nan, cpu_sys_avg_pct=float(np.mean(self.cpu)) if self.cpu else nan, **host)
        return dict(vram_base_mb=self.base, vram_peak_abs_mb=max(self.mem), vram_peak_delta_mb=max(self.mem) - self.base,
                    vram_end_delta_mb=self.mem[-1] - self.base, gpu_util_avg_pct=float(np.mean(self.util)),
                    cpu_sys_avg_pct=float(np.mean(self.cpu)) if self.cpu else nan, **host)


# ----------------------------------------------------------------------------
# Model & inference
# ----------------------------------------------------------------------------
class InvalidInput(Exception):
    pass


def build_model(name, device):
    m = getattr(tvm, name)(weights=None)  # bobot acak: beban komputasi & VRAM identik dengan model terlatih
    m.fc = torch.nn.Linear(m.fc.in_features, 2)
    return m.eval().to(device)


def validate(arr):
    if arr.ndim != 4 or tuple(arr.shape[1:]) != (IMG, IMG, 3) or arr.dtype != np.uint8:
        raise InvalidInput(f"bad shape/dtype {arr.shape} {arr.dtype}")


def norm_consts(dev):
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    return mean, std


def infer(model, arr, dev, amp, inf_mode, stream, mean, std):
    x = torch.from_numpy(arr)
    sctx = torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
    with sctx:
        x = x.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - mean) / std
        grad = torch.inference_mode() if inf_mode else torch.no_grad()
        with grad, torch.autocast(device_type="cuda" if dev != "cpu" else "cpu", dtype=torch.float16,
                                  enabled=(amp and dev != "cpu")):
            logits = model(x)
        probs = torch.softmax(logits.float(), 1)[:, 1]
        finite = bool(torch.isfinite(probs).all())  # sinkronisasi + validasi output
        if stream is not None:
            stream.synchronize()
        out = probs.cpu()
    if not finite:
        raise InvalidInput("non-finite output")
    return out.numpy()


def free_cached():
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_cpu_model(shared, model):
    with shared["cpu_lock"]:
        if shared["cpu_model"] is None:
            shared["cpu_model"] = copy.deepcopy(model).to("cpu").float().eval()
        return shared["cpu_model"]


def set_os_priority(level):
    """Prioritas PROSES di OS (mempengaruhi penjadwalan CPU, BUKAN penjadwalan kernel GPU)."""
    try:
        p = psutil.Process()
        if os.name == "nt":
            p.nice({"high": psutil.ABOVE_NORMAL_PRIORITY_CLASS, "normal": psutil.NORMAL_PRIORITY_CLASS,
                    "low": psutil.BELOW_NORMAL_PRIORITY_CLASS}[level])
        else:
            try:
                p.nice({"high": -5, "normal": 0, "low": 5}[level])
            except (psutil.AccessDenied, PermissionError):
                p.nice(5 if level == "low" else 0)  # tanpa root: hanya bisa menurunkan prioritas batch
        return f"{level}:{p.nice()}"
    except Exception as e:
        return f"n/a({type(e).__name__})"


def new_rec(spec):
    return dict(task=spec["name"], prio=spec["prio"], os_prio="", pid=os.getpid(), n_images=spec["n_images"],
                arrival_s=spec["arrival"], status="ok", error="", images_ok=0, images_skipped=0, computed_images=0,
                cache_hits=0, skipped_batches=0, oom_events=0, cpu_fallback_batches=0, final_batch_size=0,
                startup_s=0.0, start_s=None, first_result_s=None, end_s=None, lat_p50_ms=float("nan"),
                lat_p95_ms=float("nan"), torch_peak_alloc_mb=float("nan"), torch_peak_reserved_mb=float("nan"))


def finish(rec, t0):
    if rec["end_s"] is None:
        rec["end_s"] = time.time() - t0
    rec["latency_s"] = rec["end_s"] - rec["arrival_s"]
    rec["ttfr_s"] = (rec["first_result_s"] - rec["arrival_s"]) if rec["first_result_s"] is not None else float("nan")
    rec["wait_s"] = (rec["start_s"] - rec["arrival_s"]) if rec["start_s"] is not None else float("nan")
    return rec


def worse(a, b):
    return a if RANK[a] >= RANK[b] else b


# ----------------------------------------------------------------------------
# Satu task AI (dipakai oleh thread maupun proses)
# ----------------------------------------------------------------------------
def run_task(spec, cfg, shared, t0):
    rec = new_rec(spec)
    rec["os_prio"] = spec.get("os_set", "")
    rec["final_batch_size"] = cfg["batch_size"]
    try:
        dev = shared["device"]; cuda = dev == "cuda"
        model = shared.get("model")
        if model is None:  # model privat per task (atau mode proses)
            try:
                model = build_model(cfg["model"], dev)
            except OOM:
                dev, cuda = "cpu", False
                model = build_model(cfg["model"], "cpu")
                rec["status"] = worse(rec["status"], "fallback_cpu"); rec["error"] = "OOM saat init model -> CPU"
            if cuda:
                with torch.inference_mode():  # warm-up cuDNN/context (dihitung sebagai startup)
                    model(torch.zeros(1, 3, IMG, IMG, device=dev))
        rec["startup_s"] = time.time() - spec.get("launch_ts", time.time())
        rec["start_s"] = time.time() - t0

        arr_all = np.load(cfg["cache_path"], mmap_mode="r")
        N = len(arr_all)
        mean, std = norm_consts(dev)
        mean_c, std_c = norm_consts("cpu")
        stream = torch.cuda.Stream(priority=-1 if spec["prio"] == 0 else 0) if (cuda and cfg["use_streams"]) else None
        gate, cache, clock = shared.get("gate"), shared["cache"], shared["cache_lock"]
        fault, oom_left = spec.get("fault"), 3
        bs, done, fails, batch_no, lat = cfg["batch_size"], 0, 0, 0, []

        while done < spec["n_images"]:
            cur = min(bs, spec["n_images"] - done)
            idx = np.arange(done, done + cur) % N
            tb = time.perf_counter()
            arr = None
            try:
                batch_no += 1
                n_hit = 0
                if cfg["dedup"]:  # hindari komputasi redundan: lewati citra yang sudah pernah diprediksi
                    with clock:
                        need = [j for j in dict.fromkeys(idx.tolist()) if j not in cache]
                    n_hit = cur - len(need)
                    arr = arr_all[np.array(need)] if need else None
                else:
                    need, arr = None, arr_all[idx]
                if fault == "corrupt" and batch_no == 3 and arr is not None:
                    arr = arr[:, :, : IMG - 24, :]  # simulasi file/tensor terpotong
                if arr is not None:
                    validate(arr)
                if fault == "fatal" and batch_no == 4:
                    raise RuntimeError("injected fatal error")
                if arr is not None:
                    with (gate.slot(spec["prio"]) if gate else contextlib.nullcontext()):
                        if fault == "oom" and cuda and batch_no >= 5 and oom_left > 0:
                            oom_left -= 1  # lonjakan memori nyata: minta > VRAM bebas -> CUDA OOM sungguhan
                            _hog = torch.empty(int(torch.cuda.mem_get_info()[0] * 1.5), dtype=torch.uint8, device=dev)
                        probs = infer(model, arr, dev, cfg["amp"], cfg["inference_mode"], stream, mean, std)
                    if cfg["dedup"] and need:
                        with clock:
                            cache.update(zip(need, probs.tolist()))
                    rec["computed_images"] += len(arr)
                rec["cache_hits"] += n_hit
            except InvalidInput as e:  # input/output rusak -> lewati batch, tandai degraded, task lanjut
                rec["skipped_batches"] += 1; rec["images_skipped"] += cur
                rec["status"] = worse(rec["status"], "degraded"); rec["error"] = f"invalid: {e}"[:200]
                done += cur
                continue
            except OOM as e:  # CUDA OOM -> bebaskan cache, kecilkan batch, terakhir fallback CPU
                rec["oom_events"] += 1
                _hog = None
                free_cached()
                if fails < cfg["max_retries"] and bs > 1:
                    fails += 1; bs = max(1, bs // 2); rec["final_batch_size"] = bs
                    rec["status"] = worse(rec["status"], "degraded"); rec["error"] = "CUDA OOM -> batch diperkecil"
                    continue
                try:
                    cm = get_cpu_model(shared, model)
                    infer(cm, arr if arr is not None else arr_all[idx], "cpu", False, True, None, mean_c, std_c)
                    rec["cpu_fallback_batches"] += 1
                    rec["status"] = worse(rec["status"], "fallback_cpu"); rec["error"] = "CUDA OOM -> fallback CPU"
                    fails = 0
                except Exception as e2:
                    rec["status"] = "failed"; rec["error"] = f"fallback gagal: {type(e2).__name__}: {e2}"[:300]
                    break
            except Exception as e:  # error tak terduga -> task ditandai failed, task lain tetap jalan
                rec["status"] = "failed"; rec["error"] = f"{type(e).__name__}: {e}"[:300]
                break
            done += cur; rec["images_ok"] += cur
            lat.append(time.perf_counter() - tb)
            if rec["first_result_s"] is None:
                rec["first_result_s"] = time.time() - t0
        if lat:
            rec["lat_p50_ms"] = float(np.percentile(lat, 50)) * 1000
            rec["lat_p95_ms"] = float(np.percentile(lat, 95)) * 1000
        if cuda:
            if cfg["empty_cache"]:
                free_cached()  # kembalikan cache allocator ke driver
            rec["torch_peak_alloc_mb"] = torch.cuda.max_memory_allocated() / MB
            rec["torch_peak_reserved_mb"] = torch.cuda.max_memory_reserved() / MB
    except BaseException as e:  # kegagalan di luar loop (init, dll.)
        rec["status"] = "failed"; rec["error"] = f"{type(e).__name__}: {e}"[:300]
    rec["end_s"] = time.time() - t0
    return finish(rec, t0)


def make_shared(cfg, device):
    return dict(device=device, model=None, gate=None, cache={}, cache_lock=threading.Lock(),
                cpu_model=None, cpu_lock=threading.Lock())


# ----------------------------------------------------------------------------
# Strategi eksekusi
# ----------------------------------------------------------------------------
def build_shared(cfg):
    if torch is None:
        raise RuntimeError("PyTorch belum terpasang")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if cfg.get("mem_fraction") and device == "cuda":
        torch.cuda.set_per_process_memory_fraction(cfg["mem_fraction"])
    shared = make_shared(cfg, device)
    if cfg["share_model"]:
        shared["model"] = build_model(cfg["model"], device)
        arr = np.load(cfg["cache_path"], mmap_mode="r")[: cfg["batch_size"]]
        mean, std = norm_consts(device)
        infer(shared["model"], np.array(arr), device, cfg["amp"], cfg["inference_mode"], None, mean, std)
    return shared


def run_sequential(specs, cfg, shared, t0):
    out = []
    for spec in sorted(specs, key=lambda s: (s["arrival"], s["name"])):  # FIFO
        d = t0 + spec["arrival"] - time.time()
        if d > 0:
            time.sleep(d)
        spec["launch_ts"] = time.time()
        out.append(run_task(spec, cfg, shared, t0))
    return out


def run_threads(specs, cfg, shared, t0):
    if cfg["strategy"] == "threads_prio":
        shared["gate"] = PriorityGate(cfg["gate_slots"], cfg["aging"])
    resq, threads = queue.Queue(), []

    def worker(spec):
        spec["launch_ts"] = time.time()
        resq.put(run_task(spec, cfg, shared, t0))  # hasil dikembalikan lewat queue thread-safe

    for spec in sorted(specs, key=lambda s: s["arrival"]):
        d = t0 + spec["arrival"] - time.time()
        if d > 0:
            time.sleep(d)
        th = threading.Thread(target=worker, args=(spec,), daemon=True); th.start(); threads.append(th)
    for th in threads:
        th.join()
    return [resq.get() for _ in threads]


def process_entry(spec, cfg, q, t0):
    rec = None
    try:
        spec["os_set"] = set_os_priority(spec["os_prio"])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if cfg.get("mem_fraction") and device == "cuda":
            torch.cuda.set_per_process_memory_fraction(cfg["mem_fraction"])
        rec = run_task(spec, cfg, make_shared(cfg, device), t0)
    except BaseException as e:
        rec = finish(dict(new_rec(spec), status="failed", error=f"{type(e).__name__}: {e}"[:300]), t0)
    q.put(rec)


def run_processes(specs, cfg, t0, slots):
    """Scheduler di parent: heap berprioritas + batas proses aktif (admission control, non-preemptive)."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    pending = sorted(specs, key=lambda s: s["arrival"])
    ready, running, results, seq = [], {}, {}, 0
    while pending or ready or running:
        now = time.time() - t0
        while pending and pending[0]["arrival"] <= now:
            s = pending.pop(0); seq += 1
            heapq.heappush(ready, (s["prio"], seq, s))
        while ready and len(running) < slots:
            _, _, s = heapq.heappop(ready)
            s["launch_ts"] = time.time()
            p = ctx.Process(target=process_entry, args=(s, cfg, q, t0), daemon=True)
            p.start(); running[s["name"]] = (p, s)
        try:
            r = q.get(timeout=0.05); results[r["task"]] = r
        except queue.Empty:
            pass
        for name, (p, s) in list(running.items()):
            if not p.is_alive():
                p.join(); del running[name]
    while len(results) < len(specs):  # ambil sisa hasil
        try:
            r = q.get(timeout=3); results[r["task"]] = r
        except queue.Empty:
            break
    for s in specs:  # proses yang mati tanpa melapor -> tandai failed
        if s["name"] not in results:
            results[s["name"]] = finish(dict(new_rec(s), status="failed", error="proses berhenti tanpa hasil"), t0)
    return list(results.values())


# ----------------------------------------------------------------------------
# Satu skenario (dijalankan di proses terpisah agar state CUDA bersih)
# ----------------------------------------------------------------------------
def summarize(cfg, recs, mon, makespan):
    nan = float("nan")
    urg = next((r for r in recs if r["task"] == "URGENT"), None)
    bat = [r for r in recs if r["task"] != "URGENT"]
    peaks = [r["torch_peak_alloc_mb"] for r in recs if not math.isnan(r["torch_peak_alloc_mb"])]
    resv = [r["torch_peak_reserved_mb"] for r in recs if not math.isnan(r["torch_peak_reserved_mb"])]
    agg = sum if cfg["strategy"].startswith("processes") else max
    s = dict(makespan_s=makespan, throughput_img_s=sum(r["images_ok"] for r in recs) / makespan if makespan > 0 else nan,
             urgent_latency_s=urg["latency_s"] if urg else nan, urgent_ttfr_s=urg["ttfr_s"] if urg else nan,
             urgent_wait_s=urg["wait_s"] if urg else nan, urgent_startup_s=urg["startup_s"] if urg else nan,
             urgent_batch_p95_ms=urg["lat_p95_ms"] if urg else nan,
             batch_latency_mean_s=float(np.mean([r["latency_s"] for r in bat])) if bat else nan,
             torch_alloc_peak_mb=agg(peaks) if peaks else nan, torch_reserved_peak_mb=agg(resv) if resv else nan,
             n_ok=sum(r["status"] == "ok" for r in recs), n_degraded=sum(r["status"] == "degraded" for r in recs),
             n_fallback=sum(r["status"] == "fallback_cpu" for r in recs), n_failed=sum(r["status"] == "failed" for r in recs),
             images_ok_total=sum(r["images_ok"] for r in recs), computed_total=sum(r["computed_images"] for r in recs))
    s.update(mon)
    return s


def run_one(cfg):
    cfg["use_streams"] = cfg["strategy"].startswith("threads")
    specs = build_specs(cfg)
    mon = GpuMonitor(); mon.start()
    strat = cfg["strategy"]
    try:
        if strat.startswith("processes"):
            t0 = time.time()
            recs = run_processes(specs, cfg, t0, cfg["proc_slots"] if strat == "processes_prio" else len(specs))
        else:
            shared = build_shared(cfg)  # model hangat: dibangun SEBELUM jam eksperimen dimulai
            t0 = time.time()
            recs = (run_sequential if strat == "sequential" else run_threads)(specs, cfg, shared, t0)
    except BaseException as e:  # kegagalan tingkat skenario tidak boleh menghentikan suite
        t0 = time.time()
        recs = [finish(dict(new_rec(s), status="failed", error=f"scenario: {type(e).__name__}: {e}"[:300]), t0) for s in specs]
    makespan = max(r["end_s"] for r in recs)
    time.sleep(0.4)
    return dict(cfg=cfg, summary=summarize(cfg, recs, mon.stop(), makespan), tasks=recs)


# ----------------------------------------------------------------------------
# Orkestrasi suite
# ----------------------------------------------------------------------------
def system_info(args):
    info = {"CPU": platform.processor(), "CPU physical cores": psutil.cpu_count(logical=False),
            "CPU logical threads": psutil.cpu_count(), "RAM total GB": round(psutil.virtual_memory().total / 2 ** 30, 1),
            "OS": platform.platform(), "Python": sys.version.split()[0], "mp start method used": "spawn",
            "NVML": NVML, "PyTorch": getattr(torch, "__version__", "n/a")}
    if torch is not None and torch.cuda.is_available():
        pr = torch.cuda.get_device_properties(0)
        info["GPU"] = f"{pr.name} ({pr.total_memory / 2 ** 30:.1f} GB)"; info["CUDA (torch)"] = torch.version.cuda
    if NVML:
        try:
            d = pynvml.nvmlSystemGetDriverVersion()
            info["NVIDIA driver"] = d.decode() if isinstance(d, bytes) else d
        except Exception:
            pass
    info["args"] = vars(args)
    return info


def scenario_list(args, cache_path):
    base = dict(model=args.model, cache_path=cache_path, batch_size=args.batch_size, amp=True, inference_mode=True,
                share_model=True, dedup=False, empty_cache=False, gate_slots=args.gate_slots, aging=args.aging,
                proc_slots=args.proc_slots, inject_faults=False, urgent_delay=args.urgent_delay, n_batch=args.n_batch,
                images_batch=args.images_batch, images_urgent=args.images_urgent, max_retries=2,
                mem_fraction=args.mem_fraction, seed=args.seed)
    sc = []
    suites = set(args.suite.split(","))
    if suites & {"strategies", "all"}:
        sc += [dict(base, name=s, suite="strategies", strategy=s)
               for s in ["sequential", "threads", "threads_prio", "processes", "processes_prio"]]
    if suites & {"optimize", "all"}:
        ladder = [("opt0_baseline", dict(share_model=False, amp=False, inference_mode=False, batch_size=64)),
                  ("opt1_share_model+inference_mode", dict(share_model=True, amp=False, inference_mode=True, batch_size=64)),
                  ("opt2_+amp_fp16", dict(share_model=True, amp=True, inference_mode=True, batch_size=64)),
                  ("opt3_+batch16", dict(share_model=True, amp=True, inference_mode=True, batch_size=16)),
                  ("opt4_+dedup_cache", dict(share_model=True, amp=True, inference_mode=True, batch_size=16, dedup=True)),
                  ("opt5_+empty_cache", dict(share_model=True, amp=True, inference_mode=True, batch_size=16, dedup=True,
                                             empty_cache=True))]
        sc += [dict(base, name=n, suite="optimize", strategy="threads", **kw) for n, kw in ladder]
    if suites & {"faults", "all"}:
        sc += [dict(base, name=f"faults_{s}", suite="faults", strategy=s, inject_faults=True)
               for s in ["threads_prio", "processes_prio"]]
    return sc


def flatten(result, rep):
    c = result["cfg"]
    keys = {k: c[k] for k in ["suite", "name", "strategy", "batch_size", "amp", "share_model", "inference_mode",
                              "dedup", "empty_cache", "inject_faults", "gate_slots", "proc_slots"]}
    row = dict(rep=rep, **keys, **result["summary"])
    tasks = [dict(rep=rep, suite=c["suite"], name=c["name"], strategy=c["strategy"], **t) for t in result["tasks"]]
    return row, tasks


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", help="strategies | optimize | faults | all (boleh dipisah koma: optimize,faults)")
    ap.add_argument("--data_root", default="chest_xray")
    ap.add_argument("--out", default="gpu_results")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--model", default="resnet18", choices=["resnet18", "resnet50"])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--n_batch", type=int, default=3, help="jumlah task BATCH (maks 3 untuk injeksi kegagalan)")
    ap.add_argument("--images_batch", type=int, default=2048)
    ap.add_argument("--images_urgent", type=int, default=128)
    ap.add_argument("--urgent_delay", type=float, default=1.0, help="detik: task URGENT tiba setelah task BATCH berjalan")
    ap.add_argument("--gate_slots", type=int, default=1)
    ap.add_argument("--aging", type=float, default=0.0, help="unit prioritas per detik menunggu (anti-starvation)")
    ap.add_argument("--proc_slots", type=int, default=2, help="maks proses aktif pada processes_prio")
    ap.add_argument("--cache_images", type=int, default=256)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--mem_fraction", type=float, default=0.0, help="kuota VRAM per proses (0=off)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--result", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.one:  # mode internal: jalankan 1 skenario lalu tulis JSON
        cfg = json.loads(Path(args.one).read_text())
        Path(args.result).write_text(json.dumps(run_one(cfg)))
        return

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cache_path = prepare_cache(args.data_root, args.cache_images, out, args.synthetic, args.seed)
    (out / "system_info.json").write_text(json.dumps(system_info(args), indent=2, default=str))
    print(json.dumps(system_info(args), indent=2, default=str)[:1200])
    scenarios = scenario_list(args, cache_path)
    rows, trows = [], []
    for rep in range(1, args.repeats + 1):
        order = scenarios[:]; random.Random(args.seed + rep).shuffle(order)  # acak urutan -> kurangi bias termal
        for cfg in order:
            print(f"\n=== rep {rep} | {cfg['suite']} | {cfg['name']} ===", flush=True)
            with tempfile.TemporaryDirectory() as td:
                cp, rp = Path(td) / "cfg.json", Path(td) / "res.json"
                cp.write_text(json.dumps(cfg))
                try:
                    subprocess.run([sys.executable, os.path.abspath(__file__), "--one", str(cp), "--result", str(rp)],
                                   check=True, timeout=1800)
                    row, tasks = flatten(json.loads(rp.read_text()), rep)
                except Exception as e:
                    print(f"[scenario gagal] {e}")
                    row = dict(rep=rep, suite=cfg["suite"], name=cfg["name"], strategy=cfg["strategy"], n_failed=-1)
                    tasks = []
            rows.append(row); trows += tasks
            s = row
            print(f"    makespan={s.get('makespan_s', float('nan')):.1f}s  urgent_latency={s.get('urgent_latency_s', float('nan')):.2f}s  "
                  f"VRAM_peak_delta={s.get('vram_peak_delta_mb', float('nan')):.0f}MB  failed={s.get('n_failed')}", flush=True)
            pd.DataFrame(rows).to_csv(out / "scenarios.csv", index=False)
            pd.DataFrame(trows).to_csv(out / "tasks.csv", index=False)
    print("Selesai ->", out.resolve())


if __name__ == "__main__":
    main()
