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
