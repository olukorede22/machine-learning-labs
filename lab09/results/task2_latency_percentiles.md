## task2_latency_percentiles

| statistic | protocol_run_ms (100 reps) | pooled_1000_samples_ms |
|---|---|---|
| p50 | 0.334 | 0.2351 |
| p95 | 0.3973 | 0.4924 |
| p99 | 0.4863 | 0.6342 |
| mean | 0.3362 | 0.2892 |
| std | 0.05113 | 0.3254 |
| min | 0.2569 | 0.1736 |
| max | 0.6094 | 9.977 |

- Protocol run: warm-up 10, 100 repetitions, batch size 1, 1 thread(s), seed 42.
- p50 = 0.3340 ms, p95 = 0.3973 ms (1.19x p50), p99 = 0.4863 ms (1.46x p50).
- Between 10 independent runs p50 varies from 0.2026 to 0.3922 ms, p95 from 0.2214 to 0.6689 ms and p99 from 0.2413 to 1.5375 ms: the tail percentiles move much more than the median, because with 100 samples p99 is decided by one or two slow calls (OS interrupts, clock changes).
- Cold start (median of 5 fresh processes): call 1 = 0.907 ms = 2.7x the steady-state p50; call 2 = 0.300 ms; call 3 = 0.244 ms; from call 2 on it is within 10% of steady state.
- In-process warm-up calls (model already used before): first = 7.582 ms, warm-up median = 0.343 ms, steady p50 = 0.334 ms.
- Causes of cold start: lazy library initialisation, thread-pool creation, memory allocation for the first tensors, cold CPU caches and branch predictors, and the CPU leaving a low-power state. That is why the first calls are discarded as warm-up.
