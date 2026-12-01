# Lab 8 results summary

```
{
  "torch": "2.15.0+cpu",
  "python": "3.14.0",
  "platform": "Windows-11-10.0.26300-SP0",
  "machine": "AMD64",
  "cpu_count": 8,
  "quantized_backend": "onednn",
  "supported_engines": [
    "onednn"
  ],
  "mode": "full"
}
```

## task1_manual_quantization

| tensor | shape | bits | qmax | mse_per_tensor | mse_per_channel | ratio_pt_over_pc | theory_mse_pt(scale^2/12) |
|---|---|---|---|---|---|---|---|
| conv1.weight | 16x1x3x3 | 8 | 127 | 1.532e-06 | 8.183e-07 | 1.872 | 1.693e-06 |
| conv1.weight | 16x1x3x3 | 4 | 7 | 0.0006071 | 0.0003145 | 1.931 | 0.0005573 |
| conv1.weight | 16x1x3x3 | 2 | 1 | 0.03142 | 0.01446 | 2.174 | 0.02731 |
| conv2.weight | 32x16x3x3 | 8 | 127 | 1.038e-06 | 5.262e-07 | 1.972 | 1.048e-06 |
| conv2.weight | 32x16x3x3 | 4 | 7 | 0.000339 | 0.0001724 | 1.967 | 0.0003449 |
| conv2.weight | 32x16x3x3 | 2 | 1 | 0.00806 | 0.006066 | 1.329 | 0.0169 |
| fc.weight | 10x1568 | 8 | 127 | 1.037e-06 | 4.553e-07 | 2.277 | 1.035e-06 |
| fc.weight | 10x1568 | 4 | 7 | 0.0003365 | 0.0001509 | 2.229 | 0.0003405 |
| fc.weight | 10x1568 | 2 | 1 | 0.00272 | 0.002324 | 1.171 | 0.01669 |

- Hand-written int8 quantizer equals torch.quantize_per_tensor: True; torch.quantize_per_channel: True.
- conv2.weight MSE per-tensor / per-channel: 8-bit 1.04e-06 / 5.26e-07, 4-bit 3.39e-04 / 1.72e-04, 2-bit 8.06e-03 / 6.07e-03
- Symmetric 2-bit uses qmax = 1, so every weight becomes -scale, 0 or +scale (ternary).
- For 8 bits the measured MSE is close to scale^2/12 (uniform rounding error); at 2 bits the error is no longer uniform, so the formula stops matching.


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


## task2_dynamic_quantization

| backend | variant | kind | params | accuracy | size_kb | latency_ms | latency_p95_ms | acc_drop_pts | size_ratio | speedup |
|---|---|---|---|---|---|---|---|---|---|---|
| onednn | baseline fp32 | fp32 | 20490 | 0.8953 | 82.77 | 0.2155 | 0.3232 | 0 | 1 | 1 |
| onednn | baseline dynamic int8 | dynamic int8 | 20490 | 0.8964 | 37.51 | 0.2868 | 0.442 | -0.11 | 2.206 | 0.7514 |
| onednn | MLP fp32 | fp32 | 235146 | 0.8788 | 921.2 | 0.06715 | 0.1129 | 0 | 1 | 1 |
| onednn | MLP dynamic int8 | dynamic int8 | 235146 | 0.8791 | 235.4 | 0.2008 | 0.3491 | -0.03 | 3.913 | 0.3344 |

- Backend: onednn (fbgemm for Intel/AMD, qnnpack for Apple Silicon).
- Dynamic quantization stores weights as int8 and quantizes activations on the fly, but PyTorch only supports it for Linear/RNN layers. In the CNN only the final Linear layer (15,690 of 20,490 parameters) changes, so the saving is small.
- The MLP is all Linear layers, so there dynamic quantization shrinks the file about 4x.
- Latency: batch size 1, 1 CPU thread, 1000 runs after 100 warm-up runs (median of the quietest of 5 blocks). Differences of a few hundredths of a millisecond are measurement noise.


## task3_static_quantization

| backend | variant | kind | params | accuracy | size_kb | latency_ms | latency_p95_ms | acc_drop_pts | size_ratio | speedup |
|---|---|---|---|---|---|---|---|---|---|---|
| onednn | baseline fp32 | fp32 | 20490 | 0.8953 | 82.77 | 0.2155 | 0.3232 | 0 | 1 | 1 |
| onednn | baseline static int8 | static int8 | 20490 | 0.8964 | 27.48 | 0.2344 | 0.4056 | -0.11 | 3.013 | 0.9196 |

- Calibration: 500 random training images, observers fix the activation scale/zero-point of every layer, conv+ReLU are fused, weights are quantized per-channel and activations per-tensor.
- Observed input range during calibration: [-0.81, 2.02].


## task3_calibration_study

| calibration_set | input_min | input_max | test_accuracy |
|---|---|---|---|
| 500 random training images (correct) | -0.8102 | 2.023 | 0.8964 |
| 10 random training images | -0.8102 | 2.023 | 0.8954 |
| 500 images of ONE class only | -0.8102 | 2.023 | 0.8955 |
| 500 random-noise images | -4.59 | 4.629 | 0.8957 |
| 500 real images x0.1 (range too narrow) | -0.08102 | 0.2023 | 0.2982 |
| 500 real images x10 (range too wide) | -8.102 | 20.23 | 0.8834 |
| 500 blank (all-zero) images | 0 | 0 | 0.1 |

- Same model and same weights; only the data used to set the activation ranges changes.
- Calibration only decides the scale and zero-point of each activation. Any reasonable set of real images spans the same pixel range, so those rows are almost identical (differences of a few hundredths of a point are noise).
- If the calibration data does not look like real inputs, the ranges are wrong: too narrow and real values are clipped, too wide and the 256 levels are spread thinly over values that never occur, and blank data gives no usable range at all. Compare the last rows with the first.


## task4_onnx_export

| model | images_checked | max_abs_diff | within_0.0001 | argmax_agreement | onnx_size_kb | pytorch_ms | onnxruntime_ms | ort_speedup |
|---|---|---|---|---|---|---|---|---|
| baseline | 1000 | 1.144e-05 | True | 1 | 81.29 | 0.2155 | 0.041 | 5.257 |
| pruned | 1000 | 9.537e-06 | True | 1 | 36.79 | 0.114 | 0.0358 | 3.184 |
| distilled | 1000 | 9.537e-06 | True | 1 | 36.79 | 0.1296 | 0.0302 | 4.291 |

- Exported with torch.onnx.export (opset 17, dynamic batch axis); onnx.checker passed.
- Agreement is the largest absolute difference between PyTorch and ONNX Runtime logits on 1000 test images; the manual requires < 0.0001.
- Latency: batch size 1, 1 thread, median; PyTorch eager vs ONNX Runtime (CPU provider).


## task5_variant_comparison

| variant | kind | params | accuracy | acc_drop_pts | size_kb | size_ratio | latency_ms | latency_p95_ms | speedup |
|---|---|---|---|---|---|---|---|---|---|
| baseline | fp32 | 20490 | 0.8953 | 0 | 82.77 | 1 | 0.2155 | 0.3232 | 1 |
| pruned | fp32 | 9098 | 0.8874 | 0.79 | 38.33 | 2.159 | 0.114 | 0.2455 | 1.891 |
| distilled | fp32 | 9098 | 0.8864 | 0.89 | 38.33 | 2.159 | 0.1296 | 0.1858 | 1.663 |
| dynamic quant | dynamic int8 | 20490 | 0.8964 | -0.11 | 37.51 | 2.206 | 0.2868 | 0.442 | 0.7514 |
| static quant | static int8 | 20490 | 0.8964 | -0.11 | 27.48 | 3.013 | 0.2344 | 0.4056 | 0.9196 |
| pruned + static quant | static int8 | 9098 | 0.8887 | 0.66 | 15.91 | 5.201 | 0.2299 | 0.5595 | 0.9378 |
| distilled + static quant | static int8 | 9098 | 0.886 | 0.93 | 15.91 | 5.201 | 0.2168 | 0.6531 | 0.9942 |

- Cloud (accuracy first): **static quant**
- Edge (within 0.5 pt of best accuracy, lowest latency): **baseline**
- Mobile (within 1 pt of baseline, smallest size): **distilled + static quant**
- TinyML (within 2 pt of baseline, smallest size): **distilled + static quant**
- These picks follow the stated rules only; the report discusses other constraints (hardware support for int8, memory, power).
- Pruned model accuracy right after removing the filters, before fine-tuning: 0.7570.
