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
