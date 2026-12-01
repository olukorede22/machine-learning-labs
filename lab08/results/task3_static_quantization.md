## task3_static_quantization

| backend | variant | kind | params | accuracy | size_kb | latency_ms | latency_p95_ms | acc_drop_pts | size_ratio | speedup |
|---|---|---|---|---|---|---|---|---|---|---|
| onednn | baseline fp32 | fp32 | 20490 | 0.8953 | 82.77 | 0.2155 | 0.3232 | 0 | 1 | 1 |
| onednn | baseline static int8 | static int8 | 20490 | 0.8964 | 27.48 | 0.2344 | 0.4056 | -0.11 | 3.013 | 0.9196 |

- Calibration: 500 random training images, observers fix the activation scale/zero-point of every layer, conv+ReLU are fused, weights are quantized per-channel and activations per-tensor.
- Observed input range during calibration: [-0.81, 2.02].
