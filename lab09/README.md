# Lab 9: Benchmarking and acceleration concepts

Individual work. Python 3.11+ (tested with PyTorch 2.14). All settings are in `config.yaml`.

## Run (a laptop CPU is noisy, so prepare it first)

1. Plug the laptop in, set the Windows power mode to "Best performance", close every other program (browser, Teams,
   PyCharm's other windows, etc.) and do not touch the machine while the script runs (about 5 minutes).
2. Install and run:
```
pip install -r requirements.txt
python lab09.py --quick        # about 1 minute, checks that everything works (do NOT use these numbers)
python lab09.py                # full run: all 7 tasks, writes results/ and results/summary.md
```
Copy the `data` folder from `lab08` into `lab09` first to avoid downloading Fashion-MNIST again.

3. **Look up your CPU's published peaks** (task 5 needs them). The script prints the CPU name at the start.
   Search "<CPU name> specifications" (Intel ARK, AMD, or the vendor page) and fill in `config.yaml`:
   - `cpu.peak_gflops` = cores x clock in GHz x fp32 FLOPs per cycle per core (32 for AVX2 with 2 FMA units, 64 for AVX-512 with 2 FMA units; Apple/ARM: see the vendor)
   - `cpu.peak_gbs` = memory channels x transfers per second (MT/s) x 8 bytes / 1000 (for example dual-channel DDR5-5600: 2 x 5600 x 8 / 1000 = 89.6 GB/s; the vendor page often lists "max memory bandwidth" directly)
   - `cpu.name` and `cpu.source` (the URL you used)
   Then re-run only that task: `python lab09.py --task roofline`.

Single task: `python lab09.py --task protocol|latency|throughput|threads|roofline|energy|compare`.
The trained CNN is saved in `models/` and reused. `--retrain` trains it again and re-measures its energy.

| Task | What it does | Output (in `results/`) |
|---|---|---|
| 1 | Written benchmark protocol, created before any measurement | `protocol.md`, `conditions.json` |
| 2 | Single-sample latency p50/p95/p99, histogram, cold start | `task2_latency_percentiles.*`, `task2_latency_histogram.png`, `task2_cold_start.csv` |
| 3 | Throughput vs batch size 1-128, where it stops improving | `task3_throughput_vs_batch.*` (+ `.png`) |
| 4 | Speedup vs 1, 2, 4, 8, max threads against ideal | `task4_thread_scaling.*` (+ `.png`) |
| 5 | Matmul GFLOP/s, element-wise add GB/s, roofline classification | `task5_roofline.*` (+ `.png`) |
| 6 | Energy and carbon of one training run and one inference run (CodeCarbon, offline) | `task6_energy_carbon.*`, `task6_energy.json` |
| 7 | PyTorch vs ONNX Runtime, paired trials, bootstrap CI | `task7_pytorch_vs_onnxruntime.*` (+ `.png`), `onnx/cnn.onnx` |

`protocol.md` is written once and is never overwritten, so it stays older than the measurements. Delete `results/` only to start a new benchmark.
If CodeCarbon fails to install or run, the rest still works; send me the error message.
