## task3_throughput_vs_batch

| batch_size | batch_median_ms | batch_p95_ms | ms_per_image | throughput_img_s | thr_low_img_s | thr_high_img_s | speedup_vs_bs1 | gain_vs_previous_% |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.2136 | 0.2387 | 0.2136 | 4682 | 4482 | 4962 | 1 | nan |
| 2 | 0.454 | 0.5035 | 0.227 | 4405 | 4203 | 4637 | 0.941 | -5.9 |
| 4 | 0.8355 | 0.9074 | 0.2089 | 4788 | 4625 | 4936 | 1.023 | 8.7 |
| 8 | 1.422 | 1.996 | 0.1778 | 5625 | 5343 | 6230 | 1.201 | 17.5 |
| 16 | 2.639 | 2.789 | 0.1649 | 6063 | 5959 | 6168 | 1.295 | 7.8 |
| 32 | 5.039 | 6.1 | 0.1575 | 6350 | 6234 | 6481 | 1.356 | 4.7 |
| 64 | 9.652 | 11.52 | 0.1508 | 6631 | 6488 | 6742 | 1.416 | 4.4 |
| 128 | 20.07 | 21.67 | 0.1568 | 6377 | 6213 | 6498 | 1.362 | -3.8 |

- Threads: 1; warm-up 10, 100 repetitions per batch size; throughput = batch size / median batch time.
- Throughput rises from 4,682 img/s (batch 1) to a maximum of 6,631 img/s at batch 64 (1.4x).
- It stops improving at batch size 8: every further doubling gains less than 10%.
- Batch size where throughput first reaches 90% of its maximum: 16.
- Why: a larger batch amortises the fixed cost of each call (Python, operator dispatch) and reuses the weights; once the compute units or memory bandwidth are busy, more samples per call only make the call proportionally longer.
- The band in the plot is the 25th-75th percentile of the repetitions.
