# Load test (Locust, closed loop, 1 uvicorn worker, ONNX Runtime 1 thread)

30 s per level, first 3 s excluded. Client latency = end-to-end HTTP time seen by Locust (percentiles computed exactly from raw samples). Server latency = time inside `/predict` (validation + inference), from the request log.

| Users | Requests | Failures | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | server p50 | server p95 | server p99 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11271 | 0 | 425 | 2.19 | 3.03 | 3.69 | 0.226 | 0.344 | 0.459 |
| 10 | 16431 | 0 | 617 | 15.10 | 20.77 | 25.55 | 0.238 | 0.388 | 0.548 |
| 50 | 15402 | 0 | 579 | 78.28 | 114.96 | 151.64 | 0.242 | 0.435 | 0.622 |
| 100 | 14404 | 0 | 539 | 178.30 | 228.51 | 288.31 | 0.250 | 0.464 | 0.641 |

## Comparison with Lab 9 (offline, in-process)

- Lab 9 PyTorch single-sample latency p50/p95/p99: 0.334 / 0.397 / 0.486 ms.
- Lab 9 ONNX Runtime batch-1 median: 0.0322 ms (PyTorch 0.2027 ms).
- Here at 1 user the server-side p50 is 0.226 ms and the client-side p50 is 2.19 ms.
