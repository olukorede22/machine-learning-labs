## task5_roofline

| workload | kind | size | time_ms | achieved_gflops | achieved_gbs | arith_intensity_flop_per_byte | bound | pct_of_compute_peak | pct_of_bandwidth_peak | attainable_gflops | pct_of_roofline |
|---|---|---|---|---|---|---|---|---|---|---|---|
| matmul 128x128 | matmul | 128 | 0.0391 | 107.4 | nan | 21.33 | compute-bound | 28.94 | nan | 371.2 | 28.94 |
| matmul 256x256 | matmul | 256 | 0.1014 | 330.7 | nan | 42.67 | compute-bound | 89.1 | nan | 371.2 | 89.1 |
| matmul 512x512 | matmul | 512 | 0.7387 | 363.4 | nan | 85.33 | compute-bound | 97.9 | nan | 371.2 | 97.9 |
| matmul 1024x1024 | matmul | 1024 | 7.196 | 298.4 | nan | 170.7 | compute-bound | 80.39 | nan | 371.2 | 80.39 |
| matmul 2048x2048 | matmul | 2048 | 53.54 | 320.9 | nan | 341.3 | compute-bound | 86.44 | nan | 371.2 | 86.44 |
| add N=262,144 | add | 262144 | 0.0263 | 9.967 | 119.6 | 0.0833 | memory-bound | 2.685 | 175.1 | 5.692 | 175.1 |
| add N=1,048,576 | add | 1048576 | 0.1214 | 8.634 | 103.6 | 0.0833 | memory-bound | 2.326 | 151.7 | 5.692 | 151.7 |
| add N=4,194,304 | add | 4194304 | 1.712 | 2.45 | 29.4 | 0.0833 | memory-bound | 0.66 | 43.05 | 5.692 | 43.05 |
| add N=16,777,216 | add | 16777216 | 7.367 | 2.277 | 27.33 | 0.0833 | memory-bound | 0.6135 | 40.01 | 5.692 | 40.01 |
| add N=33,554,432 | add | 33554432 | 14.48 | 2.317 | 27.8 | 0.0833 | memory-bound | 0.6242 | 40.71 | 5.692 | 40.71 |
| CNN batch 1 (eager) | cnn | 1 | 0.319 | 6.469 | 1.329 | 4.869 | memory-bound | 1.743 | 1.945 | 332.5 | 1.945 |
| CNN batch 128 (eager) | cnn | 128 | 10.43 | 25.31 | 4.202 | 6.025 | compute-bound | 6.819 | 6.152 | 371.2 | 6.819 |

- Threads: 8. Peaks: 371 GFLOP/s and 68.3 GB/s from published peaks (Intel Core i7-1195G7; Intel ARK i7-1195G7 (base 2.9 GHz, 4 cores). Peak = 4 cores x 2.9 GHz x 32 FLOPs/cycle; bandwidth = 2 channels x memory speed x 8 bytes).
- Ridge point = peak FLOP/s / peak bandwidth = 5.4 FLOP/byte. Below it a workload is memory-bound, above it compute-bound.
- matmul: arithmetic intensity = 2n^3 / (3*4*n^2) = n/6 FLOP/byte (21 to 341); best achieved 363 GFLOP/s (98% of the compute peak used).
- element-wise add: arithmetic intensity = N / (3*4*N) = 1/12 = 0.083 FLOP/byte, far left of the ridge, so it is memory-bound; largest array (N=33,554,432) achieves 27.8 GB/s = 41% of the bandwidth peak.
- Small arrays fit in the CPU caches, so their 'bandwidth' is higher than DRAM bandwidth; only the largest array measures main memory.
- CNN rows use an estimated traffic (weights once per batch, every eager-mode op reads its input and writes its output once); this is an estimate, not a hardware counter. Eager PyTorch does not fuse ops, which keeps the CNN's intensity low.
- A workload far below its roofline is limited by something else: call overhead, too little parallel work, or cache misses.
