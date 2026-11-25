# Lab 7 results  (torch 2.15.0+cpu, Intel64 Family 6 Model 140 Stepping 2, GenuineIntel, latency with 1 thread(s), QUICK MODE)

## All models

| model | test acc % | params | non-zero | dense .pt KB | CSR KB | gzip KB | MMACs dense | MMACs eff. | lat bs1 ms | lat bs64 ms | energy est. uJ/img |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 78.27 | 967,406 | 967,406 | 3783 | 7564 | 3491 | 8.28 | 8.28 | 0.597 | 26.11 | 657.2 |
| global_s0 | 78.27 | 967,406 | 967,406 | 3783 | 7564 | 3491 | 8.28 | 8.28 | 0.589 | 25.85 | 657.2 |
| global_s25 | 84.22 | 967,406 | 725,660 | 3783 | 5675 | 2865 | 8.28 | 7.59 | 0.548 | 26.41 | 499.3 |
| global_s50 | 83.88 | 967,406 | 483,914 | 3783 | 3787 | 2082 | 8.28 | 6.82 | 0.590 | 26.45 | 341.1 |
| global_s75 | 82.79 | 967,406 | 242,167 | 3783 | 1898 | 1222 | 8.28 | 5.94 | 0.598 | 26.52 | 182.3 |
| global_s90 | 82.26 | 967,406 | 97,121 | 3783 | 765 | 648 | 8.28 | 5.20 | 0.594 | 26.69 | 86.1 |
| global_s95 | 81.12 | 967,406 | 48,772 | 3783 | 387 | 432 | 8.28 | 4.69 | 0.596 | 25.91 | 52.8 |
| layer_s0 | 78.27 | 967,406 | 967,406 | 3783 | 7564 | 3491 | 8.28 | 8.28 | 0.588 | 25.90 | 657.2 |
| layer_s25 | 83.46 | 967,406 | 725,660 | 3783 | 5675 | 2866 | 8.28 | 6.21 | 0.590 | 27.30 | 493.0 |
| layer_s50 | 82.32 | 967,406 | 483,914 | 3783 | 3787 | 2084 | 8.28 | 4.14 | 0.602 | 27.05 | 328.8 |
| layer_s75 | 79.42 | 967,406 | 242,168 | 3783 | 1898 | 1239 | 8.28 | 2.07 | 0.567 | 26.20 | 164.5 |
| layer_s90 | 73.03 | 967,406 | 97,121 | 3783 | 765 | 663 | 8.28 | 0.83 | 0.579 | 24.96 | 66.0 |
| layer_s95 | 50.46 | 967,406 | 48,773 | 3783 | 387 | 447 | 8.28 | 0.42 | 0.545 | 23.34 | 33.1 |
| structured_f10 | 83.13 | 874,929 | 874,929 | 3421 | nan | nan | 6.79 | 6.79 | 0.535 | 24.83 | 591.2 |
| structured_f25 | 82.74 | 722,062 | 722,062 | 2824 | nan | nan | 4.86 | 4.86 | 0.422 | 20.10 | 484.5 |
| structured_f50 | 80.82 | 479,598 | 479,598 | 1877 | nan | nan | 2.34 | 2.34 | 0.299 | 12.28 | 317.7 |
| student_plain | 75.77 | 100,638 | 100,638 | 397 | nan | nan | 1.96 | 1.96 | 0.258 | 11.58 | 73.4 |
| student_kd | 73.80 | 100,638 | 100,638 | 397 | nan | nan | 1.96 | 1.96 | 0.271 | 11.20 | 73.4 |

## Unstructured pruning: accuracy before/after fine-tune

| scope | target sparsity | acc before FT % | acc after FT % | lat bs1 ms | dense KB | CSR KB |
|---|---|---|---|---|---|---|
| global | 0.00 | 78.27 | 78.27 | 0.589 | 3783 | 7564 |
| global | 0.25 | 78.20 | 84.22 | 0.548 | 3783 | 5675 |
| global | 0.50 | 78.33 | 83.88 | 0.590 | 3783 | 3787 |
| global | 0.75 | 77.63 | 82.79 | 0.598 | 3783 | 1898 |
| global | 0.90 | 77.86 | 82.26 | 0.594 | 3783 | 765 |
| global | 0.95 | 78.45 | 81.12 | 0.596 | 3783 | 387 |
| layer | 0.00 | 78.27 | 78.27 | 0.588 | 3783 | 7564 |
| layer | 0.25 | 77.92 | 83.46 | 0.590 | 3783 | 5675 |
| layer | 0.50 | 78.04 | 82.32 | 0.602 | 3783 | 3787 |
| layer | 0.75 | 56.64 | 79.42 | 0.567 | 3783 | 1898 |
| layer | 0.90 | 10.97 | 73.03 | 0.579 | 3783 | 765 |
| layer | 0.95 | 10.00 | 50.46 | 0.545 | 3783 | 387 |

## Per-layer sparsity chosen by the global threshold at 90 %

| layer | params | sparsity |
|---|---|---|
| conv1 | 144 | 0.035 |
| conv2 | 4,608 | 0.252 |
| conv3 | 18,432 | 0.361 |
| fc1 | 940,800 | 0.916 |
| fc2 | 3,000 | 0.362 |

## Structured pruning

| filters removed | widths (c1,c2,c3) | params | param reduction | acc before FT % | acc after FT % | lat bs1 ms | lat bs64 ms | speed-up bs64 |
|---|---|---|---|---|---|---|---|---|
| 10% | 14,29,58 | 874,929 | 9.6% | 76.78 | 83.13 | 0.535 | 24.83 | 1.05x |
| 25% | 12,24,48 | 722,062 | 25.4% | 74.10 | 82.74 | 0.422 | 20.10 | 1.30x |
| 50% | 8,16,32 | 479,598 | 50.4% | 53.36 | 80.82 | 0.299 | 12.28 | 2.13x |

## Distillation (T = 4, alpha = 0.5)

| model | test acc % | params | dense KB | MMACs | lat bs1 ms | lat bs64 ms | train s |
|---|---|---|---|---|---|---|---|
| teacher (baseline) | 78.27 | 967,406 | 3783 | 8.28 | 0.597 | 26.11 | 10 |
| student, no teacher | 75.77 | 100,638 | 397 | 1.96 | 0.258 | 11.58 | 3 |
| student, KD | 73.80 | 100,638 | 397 | 1.96 | 0.271 | 11.20 | 3 |

## Sparse-kernel benchmark (fc1, median us)

| sparsity | dense bs1 | CSR bs1 | dense bs64 | CSR bs64 |
|---|---|---|---|---|
| 0.00 | 64.4 | 1536.4 | 1093.9 | 2454.3 |
| 0.25 | 65.6 | 1068.1 | 1047.3 | 1749.0 |
| 0.50 | 66.1 | 660.4 | 1038.5 | 1160.1 |
| 0.75 | 67.6 | 344.8 | 1093.9 | 572.9 |
| 0.90 | 66.2 | 140.3 | 1092.0 | 254.3 |
| 0.95 | 69.2 | 73.1 | 1071.9 | 141.7 |

## Summary by Ch. 9 efficiency pillars

| pillar | metric | Baseline | Global 90 % unstr. | Structured -50 % filters | Student, KD |
|---|---|---|---|---|---|
| Data | training samples processed (incl. fine-tune) | 10,000 | 20,000 | 20,000 | 20,000 |
| Data | extra data / labels needed | labels | none (reuses train set) | none (reuses train set) | none - teacher soft labels |
| Model | test accuracy % | 78.27 | 82.26 | 80.82 | 73.80 |
| Model | parameters (non-zero) | 967,406 (967,406) | 967,406 (97,121) | 479,598 (479,598) | 100,638 (100,638) |
| Model | best on-disk size KB | 3783 | 765 | 1877 | 397 |
| Compute | MMACs / image (dense kernels) | 8.28 | 8.28 | 2.34 | 1.96 |
| Compute | MMACs / image (ideal sparse) | 8.28 | 5.20 | 2.34 | 1.96 |
| Compute | measured latency bs1 / bs64 ms | 0.597 / 26.11 | 0.594 / 26.69 | 0.299 / 12.28 | 0.271 / 11.20 |
| Energy | est. uJ / image, dense execution | 657.2 | 657.2 | 317.7 | 73.4 |
| Energy | est. uJ / image, ideal sparse | 657.2 | 86.1 | 317.7 | 73.4 |

Energy = MACs x 4.6 pJ + weights read once from DRAM x 640 pJ/word (Horowitz 2014, 45 nm). An order-of-magnitude estimate, not a measurement.
