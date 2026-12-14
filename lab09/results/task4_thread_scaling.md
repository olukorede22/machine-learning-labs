## task4_thread_scaling

| workload | threads | median_ms | speedup | ideal_speedup | efficiency_% |
|---|---|---|---|---|---|
| CNN batch 1 | 1 | 0.2083 | 1 | 1 | 100 |
| CNN batch 1 | 2 | 0.1525 | 1.365 | 2 | 68.27 |
| CNN batch 1 | 4 | 0.1489 | 1.399 | 4 | 34.98 |
| CNN batch 1 | 8 | 0.181 | 1.151 | 8 | 14.39 |
| CNN batch 128 | 1 | 19.94 | 1 | 1 | 100 |
| CNN batch 128 | 2 | 10.77 | 1.852 | 2 | 92.62 |
| CNN batch 128 | 4 | 8.987 | 2.219 | 4 | 55.48 |
| CNN batch 128 | 8 | 5.681 | 3.51 | 8 | 43.88 |
| matmul 1024x1024 | 1 | 22.03 | 1 | 1 | 100 |
| matmul 1024x1024 | 2 | 10.75 | 2.05 | 2 | 102.5 |
| matmul 1024x1024 | 4 | 10.81 | 2.038 | 4 | 50.96 |
| matmul 1024x1024 | 8 | 7.2 | 3.059 | 8 | 38.24 |

- This CPU: 4 physical cores, 8 logical processors (hyper-threads); thread counts above 4 share physical cores.
- Speedup = time with 1 thread / time with N threads; ideal = N. Warm-up 10, 100 repetitions (10 for the matmul).
- CNN batch 1: best speedup 1.40x at 4 threads (efficiency 35%); at 8 threads 1.15x (14% of ideal).
- CNN batch 128: best speedup 3.51x at 8 threads (efficiency 44%).
- matmul 1024x1024: best speedup 3.06x at 8 threads (efficiency 38%).
- Small workloads scale badly: the per-call overhead and the synchronisation between threads do not shrink when threads are added (Amdahl's law), and a batch-1 CNN does too little work per call to keep many threads busy. A large matmul has enough independent work to scale much better, until memory bandwidth or the physical core count limits it.
