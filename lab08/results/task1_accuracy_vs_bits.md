## task1_accuracy_vs_bits

| bits | scaling | test_accuracy | drop_vs_fp32_pts |
|---|---|---|---|
| 8 | per-tensor | 0.8961 | -0.08 |
| 8 | per-channel | 0.8957 | -0.04 |
| 4 | per-tensor | 0.8813 | 1.4 |
| 4 | per-channel | 0.8869 | 0.84 |
| 2 | per-tensor | 0.1354 | 75.99 |
| 2 | per-channel | 0.3558 | 53.95 |

- fp32 baseline test accuracy = 0.8953; all three weight tensors quantized (biases and activations stay fp32), then dequantized and evaluated.
