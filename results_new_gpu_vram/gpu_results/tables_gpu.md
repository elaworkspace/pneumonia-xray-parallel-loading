
### Tabel O: tangga optimasi VRAM

| Step (kumulatif) | Makespan (s) | Throughput (img/s) | Peak RSS (MB) | VRAM peak Δ (MB) | alloc peak (MB) | reserved peak (MB) | VRAM after done Δ (MB) | Citra dihitung | Task gagal | Δ VRAM vs opt0 (%) | Speedup vs opt0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| opt0_baseline | 10.11 | 620.24 | 1383.28 | 2488.50 | 1658.89 | 2358.00 | 2488.50 | 6272 | 0 | 0.00 | 1.00 |
| opt1_share_model+inference_mode | 9.11 | 688.33 | 1319.02 | 2824.50 | 1594.19 | 2684.00 | 2824.50 | 6272 | 0 | -13.50 | 1.11 |
| opt2_+amp_fp16 | 4.54 | 1380.56 | 1445.72 | 1850.50 | 830.57 | 1704.00 | 1850.50 | 6272 | 0 | 25.64 | 2.23 |
| opt3_+batch16 | 4.90 | 1280.51 | 1428.36 | 670.50 | 286.63 | 524.00 | 670.50 | 6272 | 0 | 73.06 | 2.06 |
| opt4_+dedup_cache | 1.00 | 6245.84 | 1395.19 | 564.50 | 243.63 | 428.00 | 564.50 | 768 | 0 | 77.32 | 10.07 |
| opt5_+empty_cache | 1.10 | 5705.87 | 1402.45 | 564.50 | 243.63 | 428.00 | 280.50 | 768 | 0 | 77.32 | 9.20 |

### Tabel F: failure handling (injeksi kegagalan)

| Strategy | Task | Status | Citra OK | Citra skip | Batch skip | OOM | Fallback CPU (batch) | Batch akhir | Error flag |
|---|---|---|---|---|---|---|---|---|---|
| processes_prio | BATCH1 | degraded | 2016 | 32 | 1 | 0 | 0 | 32 | invalid: bad shape/dtype (32, 224, 200, 3) uint8 |
| processes_prio | BATCH2 | ok | 2048 | 0 | 0 | 0 | 0 | 32 | - |
| processes_prio | BATCH3 | failed | 96 | 0 | 0 | 0 | 0 | 32 | RuntimeError: injected fatal error |
| processes_prio | URGENT | ok | 128 | 0 | 0 | 0 | 0 | 32 | - |
| threads_prio | BATCH1 | degraded | 2016 | 32 | 1 | 0 | 0 | 32 | invalid: bad shape/dtype (32, 224, 200, 3) uint8 |
| threads_prio | BATCH2 | ok | 2048 | 0 | 0 | 0 | 0 | 32 | - |
| threads_prio | BATCH3 | failed | 96 | 0 | 0 | 0 | 0 | 32 | RuntimeError: injected fatal error |
| threads_prio | URGENT | ok | 128 | 0 | 0 | 0 | 0 | 32 | - |