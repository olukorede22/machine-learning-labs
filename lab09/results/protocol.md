# Benchmark protocol (Lab 9, task 1)

Written automatically by `lab09.py` on 2026-12-09T19:58:08 **before any measurement was taken** (the script creates this
file first and does not overwrite it on later runs). Every number below comes from `config.yaml`.

## 1. Question
How fast and how efficiently does the Fashion-MNIST CNN run on this CPU, and are the differences I report
(batch size, threads, runtime) larger than the run-to-run variation of the measurement itself?

## 2. Checklist (Reddi, Ch. 12.4 benchmark components)
| Component | Decision for this benchmark |
|---|---|
| Task / problem definition | Single-sample (batch size 1) image classification inference; batch sizes 1-128 for throughput |
| Dataset | Fashion-MNIST official test set (10,000 images, 28x28 grey), normalised as in Lab 6; inputs are drawn with seed 42 |
| Model | The Lab 6/8 CNN: conv16 - conv32 - linear, 20,490 parameters, about 2.06 MFLOP per image, fp32; trained for 5 epochs (Adam, lr 0.001, seed 42) |
| Metrics | Latency percentiles p50, p95, p99 (ms); throughput (images/s); speedup and efficiency against threads; achieved GFLOP/s and GB/s; energy (Wh) and CO2e (g) |
| Baseline / reference | PyTorch eager, 1 thread, batch 1 is the reference; ONNX Runtime (CPU provider) is the comparison |
| Hardware | 11th Gen Intel(R) Core(TM) i7-1195G7 @ 2.90GHz; 4 physical / 8 logical cores; Windows-11-10.0.26300-SP0 |
| Software | Python 3.14.0, PyTorch 2.15.0+cpu, NumPy 2.5.5 |
| Run rules | Warm-up 10 calls (discarded, but recorded to show cold start), then 100 timed repetitions; seed 42; timer `time.perf_counter`; garbage collection paused while timing; inference mode; threads = 1 unless the task varies them |
| Timed region | Only the model call (input tensors/arrays are prepared before; ONNX Runtime output copy is included) |
| Reporting | All results are written to `results/` with the settings; nothing is selected after seeing the numbers |

## 3. Controlled conditions
| Condition | Required | Measured at start |
|---|---|---|
| Other applications closed | yes | background CPU load 15.6% (3 s average; other applications must be closed before the run) |
| Laptop plugged in | yes | on AC power: True (None = no battery) |
| Power plan | maximum performance, no battery saver | set manually before the run |
| Free RAM | at least 4 GB | 3.9 GB free |
| Warnings raised by the script | none | background CPU load is 15.6%: close other applications |

## 4. Statistical plan (fixed before looking at results)
1. **Headline latency** = one protocol run (warm-up 10, 100 repetitions): p50, p95, p99.
   With only 100 samples p99 is essentially the 2nd largest value and is unreliable, so I also pool
   10 independent runs and report the spread of p50/p95/p99 between runs.
2. **Cold start** = the first calls of a fresh Python process (5 processes),
   compared with the steady-state p50.
3. **Throughput** = batch size / median batch time. "Stops improving" = the first batch size after which every
   further doubling gains less than 10%.
4. **Thread scaling** = time(1 thread) / time(N threads), plotted against the ideal linear speedup N.
5. **Roofline**: matmul FLOP/s = 2 n^3 / time; element-wise add bandwidth = 3*4*N bytes / time. Workloads are classified by
   arithmetic intensity against the ridge point (peak FLOP/s / peak bandwidth) of the published CPU peaks.
6. **PyTorch vs ONNX Runtime**: 10 paired trials in alternating order. The difference
   counts as real only if (a) the 95% bootstrap interval of the paired difference excludes 0 **and**
   (b) the mean difference is larger than 2 x the run-to-run standard
   deviation of the trial medians. Otherwise I report "no difference beyond noise".
7. Energy and carbon are **estimates** (CodeCarbon, offline mode, country POL); see task 6.

## 5. Known threats to validity
- Laptop CPU: turbo boost and thermal throttling change the clock speed during a run.
- Operating-system scheduling and background services add noise (visible as the p99 tail).
- A tiny model is dominated by framework overhead, so results do not transfer to large models.
- Single machine, single model, one data set.
