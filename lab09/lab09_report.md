# Lab 9: Benchmarking and acceleration concepts

Olukorede Odeinde, student ID 74363. ML Systems Engineering.
Workload: the Fashion-MNIST CNN from Labs 6 and 8 (conv16, conv32, linear; 20,490 parameters; about 2.06 MFLOP per image; fp32).
Machine: 11th Gen Intel Core i7-1195G7 (4 physical cores, 8 logical processors, base 2.9 GHz), Windows 11, Python 3.14, PyTorch 2.15 (CPU), plugged in, power mode "Best performance".
All code is in `lab09.py`, all settings in `config.yaml`, and every number below comes from the files in `results/`.

## Evidence map

| Graded evidence | File |
|---|---|
| Written protocol (created before any measurement) | `results/protocol.md` |
| Latency percentiles and histogram | `results/task2_latency_percentiles.md`, `results/task2_latency_histogram.png` |
| Throughput scaling plot | `results/task3_throughput_vs_batch.png` |
| Thread scaling plot against ideal | `results/task4_thread_scaling.png` |
| Roofline classification | `results/task5_roofline.md`, `results/task5_roofline.png` |
| Energy and carbon | `results/task6_energy_carbon.md`, `results/task6_energy.json` |
| PyTorch vs ONNX Runtime comparison | `results/task7_pytorch_vs_onnxruntime.md`, `.png` |

## Task 1: Benchmark protocol

The script writes `results/protocol.md` as its first action and never overwrites it, so the file is older than every measurement (it was created on 2026-12-09 at 19:58:08, before the first timing). It covers the checklist from Reddi Ch. 12.4: task definition, dataset, model, metrics, baseline, hardware and software, run rules, timed region and reporting. It also fixes the statistics before any result was seen:

- **Workload:** single-sample (batch 1) inference of the CNN on Fashion-MNIST test images, inputs drawn with seed 42.
- **Metrics:** latency p50, p95, p99 and throughput.
- **Run rules:** warm-up 10 calls, 100 timed repetitions, seed 42, `time.perf_counter`, garbage collection paused during timing, inference mode, 1 thread unless the task varies it.
- **Decision rule for the runtime comparison (task 7):** a difference counts as real only if the 95% bootstrap interval of the paired difference excludes 0 and the mean difference is larger than 2 times the run-to-run standard deviation.

**Controlled conditions, and where I fell short.** The script measures the conditions instead of trusting me:

| Condition | Required | Measured |
|---|---|---|
| Plugged in | yes | yes (on AC power) |
| Power mode | Best performance | set manually |
| Background CPU load | as low as possible (script warns above 15%) | **15.6%** at start, 15.4% at end |
| Free RAM | at least 4 GB | **3.9 GB** |

Two conditions were slightly out of the required range: background CPU load was just over the 15% warning threshold, and free RAM was 3.9 GB instead of 4 GB. I closed my applications, but some background process (probably Windows services or antivirus) kept about 15% of the CPU busy. I did not rerun the benchmark. The effect is visible below: single runs differ more than I expected, which is why I report spread everywhere and do not rely on one number.

## Task 2: Single-sample latency

Protocol run (warm-up 10, 100 repetitions, batch 1, 1 thread), plus 10 further independent runs pooled (1,000 samples):

| statistic | protocol run (100 reps) | pooled (1,000 samples) |
|---|---|---|
| p50 | 0.334 ms | 0.235 ms |
| p95 | 0.397 ms | 0.492 ms |
| p99 | 0.486 ms | 0.634 ms |
| mean | 0.336 ms | 0.289 ms |
| std | 0.051 ms | 0.325 ms |
| min | 0.257 ms | 0.174 ms |
| max | 0.609 ms | 9.977 ms |

![Latency histogram and cold start](results/task2_latency_histogram.png)

**What the numbers show**
- **The headline run looked calmer than the data really is.** In the protocol run p95 is 1.19 times and p99 is 1.46 times the median. In the pooled 1,000 samples they are 2.09 and 2.70 times the median, and the slowest single call took 9.98 ms, about 40 times the median. With only 100 samples, p99 is decided by the second-slowest call, so it cannot see rare slow events.
- **Even the median moves between runs.** Across the 10 independent runs p50 ranged from 0.203 to 0.392 ms, p95 from 0.221 to 0.669 ms and p99 from 0.241 to 1.538 ms. The protocol run (the first one, 0.334 ms) was slower than the pooled median (0.235 ms) and slower than the later batch-1 measurements in tasks 3, 4 and 7 (0.203 to 0.214 ms). My explanation is a hypothesis, not something I measured: the protocol run came right after the 82-second training run that used all 8 threads, so the CPU was probably hot and its clock lower. A 60-second idle pause before measuring would be the fix, and I did not add it.
- **Cold start.** Measured in 5 fresh Python processes, the first call took 0.907 ms, which is 2.7 times the protocol p50 (3.9 times the pooled p50 of 0.235 ms). From the second call on the latency was within 10% of steady state (call 2: 0.300 ms, call 3: 0.244 ms). In the benchmark process itself the first warm-up call took 7.58 ms, because the thread count had just been changed from 8 to 1 and the new tensor shapes were used for the first time. Typical causes are lazy library initialisation, thread-pool creation, first memory allocations, cold caches and branch predictors, and the CPU leaving a low-power state. That is why the first calls are discarded as warm-up.

## Task 3: Throughput against batch size

1 thread, warm-up 10, 100 repetitions per batch size; throughput = batch size / median batch time.

| batch | batch time (ms) | ms per image | throughput (img/s) | gain vs previous |
|---|---|---|---|---|
| 1 | 0.214 | 0.214 | 4,682 | |
| 2 | 0.454 | 0.227 | 4,405 | -5.9% |
| 4 | 0.836 | 0.209 | 4,788 | +8.7% |
| 8 | 1.422 | 0.178 | 5,625 | +17.5% |
| 16 | 2.639 | 0.165 | 6,063 | +7.8% |
| 32 | 5.039 | 0.158 | 6,350 | +4.7% |
| 64 | 9.652 | 0.151 | 6,631 | +4.4% |
| 128 | 20.07 | 0.157 | 6,377 | -3.8% |

![Throughput against batch size](results/task3_throughput_vs_batch.png)

**Where it stops improving.** The last doubling that still gained more than 10% was 4 to 8, so by my pre-defined rule throughput stops improving at **batch 8**. It reaches 90% of its maximum at batch 16, peaks at batch 64 (6,631 img/s, 1.42 times batch 1) and falls slightly at batch 128. The gains between 16 and 64 are small (4 to 8% per doubling), and a single run has several percent of noise, so I would describe it as a plateau starting at 8 to 16.

**Why.** A larger batch spreads the fixed cost of each call (Python, operator dispatch) over more images and reuses the weights, so time per image drops by 29% from batch 1 to batch 64. After that the CPU is doing real work for most of each call, so more images per call only make the call longer. The small drop at batch 128 is probably cache pressure: a batch-128 activation tensor after the first convolution is about 6.4 MB, larger than the 5 MB L2 cache that this CPU has (cache size from the public specs; I did not test the cache explanation). The speedup is only 1.4 times because this model is tiny and I ran it on one thread.

## Task 4: Thread scaling

Speedup = time with 1 thread divided by time with N threads. This CPU has 4 physical cores and 8 logical processors, so thread counts above 4 share cores.

| workload | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---|---|---|---|
| CNN batch 1 | 1.00 | 1.37 (68%) | 1.40 (35%) | 1.15 (14%) |
| CNN batch 128 | 1.00 | 1.85 (93%) | 2.22 (55%) | 3.51 (44%) |
| matmul 1024x1024 | 1.00 | 2.05 (103%) | 2.04 (51%) | 3.06 (38%) |
| ideal | 1 | 2 | 4 | 8 |

(efficiency = speedup / ideal, in brackets)

![Thread scaling](results/task4_thread_scaling.png)

**Observations**
- **Batch 1 hardly scales.** The best speedup is 1.40 times at 4 threads, and 8 threads are slower than 4 (1.15 times). One image is about 2 MFLOP, which is only about 0.15 ms of work, so thread start-up and synchronisation cost as much as the computation they save (Amdahl's law: the serial part and the overhead do not shrink).
- **Larger work scales better.** The batch-128 CNN reaches 3.51 times at 8 threads, and the 1024x1024 matmul 3.06 times. Neither gets near the ideal 8 times: hyper-threads share the execution units of a physical core, the laptop CPU has a power limit (28 W class) that lowers the clock when more cores are busy, and memory bandwidth is shared.
- **Two odd values I cannot fully explain.** The matmul shows 2.05 times with 2 threads (above the ideal, which is only possible through noise or cache effects) and no gain from 2 to 4 threads. The matmul used only 10 repetitions and the machine had a background load of about 15%, so I treat these two points as noisy and not as real behaviour.
- **Practical consequence:** for batch-1 inference on this model, use 1 or 2 threads, and use the other cores to run several requests in parallel, which gives better total throughput than using many threads on one request.

## Task 5: Roofline-style experiment

**Peaks used (published, from the CPU specification).**
- Compute peak: 4 cores x 2.9 GHz base clock x 32 fp32 FLOPs per cycle per core = **371.2 GFLOP/s**. This uses the base clock; with the all-core turbo clock of 4.6 GHz the peak would be about 589 GFLOP/s, but a 28 W laptop chip rarely holds that clock.
- Memory bandwidth: 2 channels x 4267 MT/s x 8 bytes = **68.3 GB/s** (assuming dual-channel LPDDR4x-4267; if my RAM runs slower, this number is lower).
- Ridge point = 371.2 / 68.3 = **5.4 FLOP per byte**.

**Matrix multiplication** (8 threads, FLOP/s = 2 n^3 / time; arithmetic intensity = 2n^3 / (3 x 4 x n^2) = n/6):

| n | time (ms) | GFLOP/s | % of 371 peak | intensity (FLOP/B) | class |
|---|---|---|---|---|---|
| 128 | 0.039 | 107 | 29% | 21 | compute-bound |
| 256 | 0.101 | 331 | 89% | 43 | compute-bound |
| 512 | 0.739 | 363 | 98% | 85 | compute-bound |
| 1024 | 7.196 | 298 | 80% | 171 | compute-bound |
| 2048 | 53.54 | 321 | 86% | 341 | compute-bound |

**Element-wise add** (bandwidth = 3 x 4 x N bytes / time; intensity = 1/12 = 0.083 FLOP/B):

| N (floats) | GB/s | % of 68.3 peak |
|---|---|---|
| 262,144 | 119.6 | 175% |
| 1,048,576 | 103.6 | 152% |
| 4,194,304 | 29.4 | 43% |
| 16,777,216 | 27.3 | 40% |
| 33,554,432 | 27.8 | 41% |

![Roofline](results/task5_roofline.png)

**Classification**
- **Matmul is compute-bound at every size** tested: its intensity (21 to 341 FLOP/B) is far to the right of the ridge point, and the best sizes reach 98% of the compute peak. Size 128 is the exception in performance (only 29% of the peak) even though its intensity is high: the matrix is too small to keep 8 threads busy, so call overhead dominates, not memory.
- **Element-wise add is memory-bound:** its intensity (0.083) is about 65 times below the ridge, so memory speed decides its performance, and the compute units are used at under 3%. The two smallest arrays show 152% to 175% of the DRAM peak because they fit in the CPU caches (the measurement is then of cache speed, not of main memory). Only the three largest arrays measure DRAM, and they reach about 41% of the published peak (27.8 GB/s). Part of the gap is probably that a write also reads the destination line first on this kind of CPU, so real traffic is about 4 x 4 x N bytes and not the 3 x 4 x N the formula counts (that would give 37 GB/s, 54% of the peak); I did not verify this with a counter. Published peaks are also never fully reached by one program.
- **The CNN as a workload** (extra rows, with a traffic estimate that counts weights once per batch and each eager-mode operation reading its input and writing its output once; an estimate, not a hardware counter):
  - Batch 1: intensity 4.9 FLOP/B, just below the ridge, so classified memory-bound, but it reaches only 6.5 GFLOP/s (1.9% of its roofline).
  - Batch 128: intensity 6.0, just above the ridge, classified compute-bound, and reaches 25.3 GFLOP/s (6.8% of its roofline).
  - Both sit very close to the ridge and very far below the roof, so the classification is not what limits them. They are limited by per-call overhead and by eager PyTorch running one small operation after another without fusing them, which keeps the intensity low. A larger batch, fused operators or a graph runtime (see task 7) are the ways to move the CNN up.

## Task 6: Energy and carbon (CodeCarbon)

CodeCarbon in offline mode with the country set to Poland. One training run (5 epochs, 55,000 images, all 8 threads) and one inference run (100,000 predictions, batch 1, 1 thread, made of 10 passes over 10,000 test images so the run lasts long enough to measure):

| run | time | energy | CO2e | average power |
|---|---|---|---|---|
| Training run | 81.7 s | 0.668 Wh | 0.393 g | 29.4 W |
| Inference run (100,000 predictions) | 24.5 s | 0.168 Wh | 0.099 g | 24.7 W |
| One inference (derived) | 0.24 ms | 1.68 uWh (about 6 mJ) | 0.99 ug | |

**Reading the numbers**
- **Training versus inference.** The energy of 398,000 single-image predictions equals the energy of the whole training run. A model that serves more than that number of requests spends more energy on inference over its life than it did on training, and one million predictions would cause about 1 g of CO2e. For a model used by many people, the lifetime inference energy dominates, which is the point of the training-versus-inference discussion in Ch. 18.3.4. For this tiny model the absolute numbers are very small (training is about 2.4 kJ, the energy of keeping a 30 W laptop running for 80 seconds).
- **Carbon factor.** The ratio of the two columns for the training run (0.393 g / 0.000668 kWh) shows CodeCarbon used about 590 g CO2e per kWh for Poland.
- **Measurement mode.** CodeCarbon reported the mode `windows_emi` (Windows' energy meter interface) for CPU power, with 22.7 W for training and 29.7 W for inference, so it did not fall back to a pure TDP guess on my machine. I did not check what exactly that interface measures on this laptop.

**Why these are estimates, not measurements**
1. The power value comes from an interface exposed by the operating system and hardware (and, on other machines, from a TDP-and-load model), not from a meter at the wall plug.
2. RAM power is a constant per GB, not measured.
3. The carbon factor is a national yearly average for Poland, not the real grid mix at the hour I ran it.
4. It does not include the screen, power-supply losses, cooling or the idle baseline of the laptop, nor the embodied carbon of making the hardware.
5. Power is sampled once per second, so short runs are coarse.
6. Background programs share the CPU. A sign of this is that the one-thread inference run shows 24.7 W on average, close to the 29.4 W of the 8-thread training run, which suggests the figure contains a large baseline (idle power and background work) and not only the work of my program.

I therefore treat the values as order-of-magnitude figures. The break-even count of 398,000 predictions, for instance, could easily be off by a factor of two in either direction.

## Task 7: PyTorch against ONNX Runtime

Same protocol for both: 1 thread, warm-up 10, 100 repetitions per trial, the same inputs (seed 42), ONNX Runtime CPU provider, opset 17. I ran **10 paired trials** in alternating order (PyTorch first, then ONNX Runtime first, and so on) so that clock and temperature drift hits both equally. Run-to-run variation is the standard deviation of the trial medians. The outputs of the two runtimes agree to 5.7e-6 (maximum absolute logit difference; limit 1e-4).

| batch | PyTorch median | ONNX Runtime median | difference (PyTorch - ORT) | 95% CI of difference | difference / run-to-run SD | p (sign-flip permutation) | ratio |
|---|---|---|---|---|---|---|---|
| 1 | 0.2027 ms (CV 5.5%) | 0.0322 ms (CV 11.3%) | 0.1705 ms | [0.1655, 0.1784] | 20.5 | 0.0030 | 6.3x |
| 32 | 4.673 ms (CV 1.1%) | 0.664 ms (CV 5.1%) | 4.009 ms | [3.982, 4.036] | 92.2 | 0.0019 | 7.0x |

![PyTorch against ONNX Runtime](results/task7_pytorch_vs_onnxruntime.png)

**Does the difference exceed the run-to-run variation? Yes, for both batch sizes.** The gap is 20 and 92 times the run-to-run standard deviation (my rule asked for 2 times), the 95% intervals are far from zero, and the p-values (0.003 and 0.002) are at the smallest value that 10 paired trials can produce (the permutation test has only 2^10 = 1,024 sign patterns), so I do not read them as more than "as small as this design allows". Across all my batch-1 PyTorch measurements in this lab (medians between 0.20 and 0.39 ms) none comes close to the ONNX Runtime median of 0.032 ms.

**What the comparison does and does not show**
- ONNX Runtime is about 6 to 7 times faster on this model, on this CPU, with one thread. Part of the gap is that eager PyTorch pays Python and operator-dispatch overhead on each of this model's few small operators, while ONNX Runtime runs an optimised graph (for example fused convolution and ReLU). That overhead matters less for large models, so I do not claim ONNX Runtime is faster in general.
- ONNX Runtime's relative variation between trials (CV 5 to 11%) is larger than PyTorch's, probably because its calls are so short (0.03 ms) that the timer resolution and small OS interruptions weigh more.
- The comparison is fair on threads, inputs and warm-up, but not identical in every detail: ONNX Runtime receives NumPy arrays and PyTorch tensors (prepared before timing in both cases), and ONNX Runtime applies its default graph optimisations.

## Conclusions and limitations

1. **Report spread, not a single number.** A single protocol run gave p99 = 0.49 ms, while 1,000 pooled samples gave 0.63 ms and a worst case of 9.98 ms; even the median varied between 0.20 and 0.39 ms across runs.
2. **Batching helps up to a point.** Throughput grows only 1.4 times and flattens at batch 8 to 16 on one thread.
3. **More threads are not always faster.** Batch-1 inference gets at most 1.4 times from threads and gets worse at 8; large workloads reach 3 to 3.5 times at 8 threads.
4. **Roofline view.** Matmul is compute-bound and reaches up to 98% of the base-clock peak; element-wise add is memory-bound at about 41% of the published bandwidth; the CNN sits near the ridge but far below the roof, limited by overhead.
5. **Energy** is small in absolute terms but only an estimate; inference overtakes training after about 400,000 predictions.
6. **Runtime choice.** ONNX Runtime gave a real 6 to 7 times speedup here, far outside the run-to-run noise.

**Limitations.** One laptop, one small model, one data set. Background CPU load of about 15% and 3.9 GB of free RAM were slightly outside my intended conditions. I did not control for CPU temperature (no cool-down after training, which probably made the first run slower). Peaks come from the specification sheet and are not reachable in practice, and the CNN traffic in the roofline is an estimate. The trial counts (10) limit how small a p-value can be and how well the tails are estimated.
