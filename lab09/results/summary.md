# Lab 9 summary
CPU: 11th Gen Intel(R) Core(TM) i7-1195G7 @ 2.90GHz (4 physical / 8 logical), torch 2.15.0+cpu, mode full

- Task 2: p50 0.334 ms, p95 0.397 ms, p99 0.486 ms; first call 2.7x steady state
- Task 3: 4,682 img/s at batch 1 -> 6,631 img/s at batch 64; stops improving at batch 8
- Task 4: CNN batch 1 1.40x at 4 threads; CNN batch 128 3.51x at 8 threads; matmul 1024x1024 3.06x at 8 threads
- Task 5: matmul up to 363 GFLOP/s (published peak 371); add 27.8 GB/s (peak 68.3); ridge 5.4 FLOP/B; CPU: Intel Core i7-1195G7
- Task 6: training 0.668 Wh / 0.393 g CO2e; inference run 0.1678 Wh / 0.0988 g
- Task 7: batch 1: PyTorch 0.203 ms vs ORT 0.032 ms, exceeds run-to-run variation (20.5 SD); batch 32: PyTorch 4.673 ms vs ORT 0.664 ms, exceeds run-to-run variation (92.2 SD)

Conditions at start: AC power True, background CPU 15.6%; at end: AC power True, background CPU 15.4%.
