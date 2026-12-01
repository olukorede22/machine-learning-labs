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
