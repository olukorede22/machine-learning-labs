## task7_pytorch_vs_onnxruntime

| batch | pytorch_median_ms | pytorch_sd_ms | pytorch_cv_% | ort_median_ms | ort_sd_ms | ort_cv_% | diff_ms (pt-ort) | ci95_low | ci95_high | diff_over_sd | permutation_p | ratio_pt/ort | exceeds_run_to_run_variation | faster |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.2027 | 0.01122 | 5.534 | 0.03218 | 0.003628 | 11.27 | 0.1705 | 0.1655 | 0.1784 | 20.45 | 0.003 | 6.297 | True | ONNX Runtime |
| 32 | 4.673 | 0.0515 | 1.102 | 0.664 | 0.03363 | 5.065 | 4.009 | 3.982 | 4.036 | 92.17 | 0.0019 | 7.037 | True | ONNX Runtime |

- Same protocol for both runtimes: 1 thread(s), warm-up 10, 100 repetitions per trial, 10 paired trials in alternating order, same inputs (seed 42), CPU provider, ONNX opset 17. Outputs agree to 5.72e-06 (max abs logit difference; limit 0.0001).
- Run-to-run variation = standard deviation of the trial medians. Decision rule (fixed in protocol.md): the difference is real only if the 95% bootstrap CI of the paired difference excludes 0 and the mean difference exceeds 2 x the pooled run-to-run SD.
- Batch 1: PyTorch 0.2027 ms (CV 5.5%) vs ONNX Runtime 0.0322 ms (CV 11.3%); difference 0.1705 ms = 20.5 x run-to-run SD, CI [0.1655, 0.1784], p = 0.0030 -> EXCEEDS run-to-run variation: ONNX Runtime is faster (6.30x).
- Batch 32: PyTorch 4.6727 ms (CV 1.1%) vs ONNX Runtime 0.6640 ms (CV 5.1%); difference 4.0086 ms = 92.2 x run-to-run SD, CI [3.9820, 4.0357], p = 0.0019 -> EXCEEDS run-to-run variation: ONNX Runtime is faster (7.04x).
- Limits: one machine, one small model, CPU only. ONNX Runtime is not 'faster in general': for this model part of the gap is Python and operator-dispatch overhead in eager PyTorch, which matters less for larger models.
