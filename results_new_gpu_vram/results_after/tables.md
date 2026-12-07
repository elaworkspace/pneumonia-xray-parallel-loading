
### Stage: train

| Method | Workers | Time/Epoch (s) | Total Time (s) | CPU Usage % | GPU Usage % | Throughput (img/s) | Speedup | Efficiency % | Data wait % | RAM peak Δ (MB) | RSS tree (MB) | VRAM device peak (MB) | VRAM torch alloc (MB) | Kernel % | IOwait % | Ctx-switch/s | Cores used (proc) | Cores busy (sys est) | AUC | Sensitivity | Specificity | Acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sequential | 0 | 65.47 | 196.40 | 16.60 | 21.49 | 79.67 | 1.00 | - | 77.60 | 272.51 | 408.84 | 1172.50 | 570.07 | 6.50 | 0.00 | 46592.53 | 0.98 | 1.99 | 0.97 | 0.98 | 0.75 | 0.89 |
| multithreading | 4 | 16.65 | 49.96 | 47.11 | 85.71 | 313.23 | 3.93 | 98.29 | 11.69 | 413.56 | 563.07 | 1172.50 | 570.07 | 13.12 | 0.00 | 31855.56 | 4.36 | 5.65 | 0.96 | 1.00 | 0.56 | 0.83 |
| multiprocessing | 2 | 28.30 | 84.90 | 30.95 | 47.26 | 184.32 | 2.31 | 115.67 | 48.25 | 1313.32 | 1857.49 | 1172.50 | 570.07 | 10.71 | 0.00 | 27984.39 | 0.58 | 3.71 | 0.96 | 0.99 | 0.58 | 0.84 |