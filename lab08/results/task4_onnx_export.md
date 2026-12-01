## task4_onnx_export

| model | images_checked | max_abs_diff | within_0.0001 | argmax_agreement | onnx_size_kb | pytorch_ms | onnxruntime_ms | ort_speedup |
|---|---|---|---|---|---|---|---|---|
| baseline | 1000 | 1.144e-05 | True | 1 | 81.29 | 0.2155 | 0.041 | 5.257 |
| pruned | 1000 | 9.537e-06 | True | 1 | 36.79 | 0.114 | 0.0358 | 3.184 |
| distilled | 1000 | 9.537e-06 | True | 1 | 36.79 | 0.1296 | 0.0302 | 4.291 |

- Exported with torch.onnx.export (opset 17, dynamic batch axis); onnx.checker passed.
- Agreement is the largest absolute difference between PyTorch and ONNX Runtime logits on 1000 test images; the manual requires < 0.0001.
- Latency: batch size 1, 1 thread, median; PyTorch eager vs ONNX Runtime (CPU provider).
