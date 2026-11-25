# Lab 7 results  (torch 2.15.0+cu132, x86_64, latency with 1 thread(s))

## All models

| model | test acc % | params | non-zero | dense .pt KB | CSR KB | gzip KB | MMACs dense | MMACs eff. | lat bs1 ms | lat bs64 ms | energy est. uJ/img |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 92.55 | 967,406 | 967,406 | 3783 | 7564 | 3523 | 8.28 | 8.28 | 0.776 | 21.79 | 657.2 |
| global_s0 | 92.55 | 967,406 | 967,406 | 3783 | 7564 | 3523 | 8.28 | 8.28 | 0.736 | 21.33 | 657.2 |
| global_s25 | 92.99 | 967,406 | 725,660 | 3783 | 5675 | 2879 | 8.28 | 7.49 | 0.800 | 20.62 | 498.9 |
| global_s50 | 93.12 | 967,406 | 483,914 | 3783 | 3787 | 2073 | 8.28 | 6.61 | 0.724 | 19.24 | 340.1 |
| global_s75 | 93.24 | 967,406 | 242,168 | 3783 | 1898 | 1207 | 8.28 | 4.91 | 0.714 | 18.24 | 177.6 |
| global_s90 | 92.85 | 967,406 | 97,121 | 3783 | 765 | 644 | 8.28 | 2.98 | 0.777 | 22.16 | 75.9 |
| global_s95 | 92.40 | 967,406 | 48,772 | 3783 | 387 | 435 | 8.28 | 2.00 | 0.744 | 22.07 | 40.4 |
| layer_s0 | 92.55 | 967,406 | 967,406 | 3783 | 7564 | 3523 | 8.28 | 8.28 | 0.738 | 21.38 | 657.2 |
| layer_s25 | 93.17 | 967,406 | 725,660 | 3783 | 5675 | 2879 | 8.28 | 6.21 | 0.734 | 21.15 | 493.0 |
| layer_s50 | 93.07 | 967,406 | 483,914 | 3783 | 3787 | 2076 | 8.28 | 4.14 | 0.748 | 21.19 | 328.8 |
| layer_s75 | 92.66 | 967,406 | 242,168 | 3783 | 1898 | 1212 | 8.28 | 2.07 | 0.752 | 21.80 | 164.5 |
| layer_s90 | 90.77 | 967,406 | 97,122 | 3783 | 765 | 650 | 8.28 | 0.83 | 0.739 | 20.78 | 66.0 |
| layer_s95 | 86.24 | 967,406 | 48,773 | 3783 | 387 | 439 | 8.28 | 0.42 | 0.767 | 21.30 | 33.1 |
| structured_f10 | 92.85 | 874,929 | 874,929 | 3421 | nan | nan | 6.79 | 6.79 | 0.680 | 19.81 | 591.2 |
| structured_f25 | 92.96 | 722,062 | 722,062 | 2824 | nan | nan | 4.86 | 4.86 | 0.560 | 16.69 | 484.5 |
| structured_f50 | 92.67 | 479,598 | 479,598 | 1877 | nan | nan | 2.34 | 2.34 | 0.369 | 10.18 | 317.7 |
| student_plain | 90.81 | 100,638 | 100,638 | 397 | nan | nan | 1.96 | 1.96 | 0.215 | 9.29 | 73.4 |
| student_kd | 90.61 | 100,638 | 100,638 | 397 | nan | nan | 1.96 | 1.96 | 0.234 | 9.64 | 73.4 |

## Unstructured pruning: accuracy before/after fine-tune

| scope | target sparsity | acc before FT % | acc after FT % | lat bs1 ms | dense KB | CSR KB |
|---|---|---|---|---|---|---|
| global | 0.00 | 92.55 | 92.55 | 0.736 | 3783 | 7564 |
| global | 0.25 | 92.53 | 92.99 | 0.800 | 3783 | 5675 |
| global | 0.50 | 92.47 | 93.12 | 0.724 | 3783 | 3787 |
| global | 0.75 | 91.73 | 93.24 | 0.714 | 3783 | 1898 |
| global | 0.90 | 82.20 | 92.85 | 0.777 | 3783 | 765 |
| global | 0.95 | 69.47 | 92.40 | 0.744 | 3783 | 387 |
| layer | 0.00 | 92.55 | 92.55 | 0.738 | 3783 | 7564 |
| layer | 0.25 | 92.29 | 93.17 | 0.734 | 3783 | 5675 |
| layer | 0.50 | 90.54 | 93.07 | 0.748 | 3783 | 3787 |
| layer | 0.75 | 73.38 | 92.66 | 0.752 | 3783 | 1898 |
| layer | 0.90 | 44.70 | 90.77 | 0.739 | 3783 | 765 |
| layer | 0.95 | 16.46 | 86.24 | 0.767 | 3783 | 387 |

## Per-layer sparsity chosen by the global threshold at 90 %

| layer | params | sparsity |
|---|---|---|
| conv1 | 144 | 0.111 |
| conv2 | 4,608 | 0.573 |
| conv3 | 18,432 | 0.654 |
| fc1 | 940,800 | 0.907 |
| fc2 | 3,000 | 0.771 |

## Structured pruning

| filters removed | widths (c1,c2,c3) | params | param reduction | acc before FT % | acc after FT % | lat bs1 ms | lat bs64 ms | speed-up bs64 |
|---|---|---|---|---|---|---|---|---|
| 10% | 14,29,58 | 874,929 | 9.6% | 91.97 | 92.85 | 0.680 | 19.81 | 1.10x |
| 25% | 12,24,48 | 722,062 | 25.4% | 87.28 | 92.96 | 0.560 | 16.69 | 1.31x |
| 50% | 8,16,32 | 479,598 | 50.4% | 83.14 | 92.67 | 0.369 | 10.18 | 2.14x |

## Distillation (T = 4, alpha = 0.5)

| model | test acc % | params | dense KB | MMACs | lat bs1 ms | lat bs64 ms | train s |
|---|---|---|---|---|---|---|---|
| teacher (baseline) | 92.55 | 967,406 | 3783 | 8.28 | 0.776 | 21.79 | 239 |
| student, no teacher | 90.81 | 100,638 | 397 | 1.96 | 0.215 | 9.29 | 96 |
| student, KD | 90.61 | 100,638 | 397 | 1.96 | 0.234 | 9.64 | 97 |

## Sparse-kernel benchmark (fc1, median us)

| sparsity | dense bs1 | CSR bs1 | dense bs64 | CSR bs64 |
|---|---|---|---|---|
| 0.00 | 171.2 | 1932.9 | 943.1 | 2991.6 |
| 0.25 | 144.1 | 1076.3 | 688.4 | 1981.0 |
| 0.50 | 154.9 | 911.6 | 998.2 | 1681.0 |
| 0.75 | 158.1 | 600.7 | 964.6 | 895.2 |
| 0.90 | 146.6 | 139.7 | 985.8 | 416.9 |
| 0.95 | 163.2 | 62.5 | 989.6 | 194.9 |

## Summary by Ch. 9 efficiency pillars

| pillar | metric | Baseline | Global 90 % unstr. | Structured -50 % filters | Student, KD |
|---|---|---|---|---|---|
| Data | training samples processed (incl. fine-tune) | 480,000 | 660,000 | 660,000 | 960,000 |
| Data | extra data / labels needed | labels | none (reuses train set) | none (reuses train set) | none - teacher soft labels |
| Model | test accuracy % | 92.55 | 92.85 | 92.67 | 90.61 |
| Model | parameters (non-zero) | 967,406 (967,406) | 967,406 (97,121) | 479,598 (479,598) | 100,638 (100,638) |
| Model | best on-disk size KB | 3783 | 765 | 1877 | 397 |
| Compute | MMACs / image (dense kernels) | 8.28 | 8.28 | 2.34 | 1.96 |
| Compute | MMACs / image (ideal sparse) | 8.28 | 2.98 | 2.34 | 1.96 |
| Compute | measured latency bs1 / bs64 ms | 0.776 / 21.79 | 0.777 / 22.16 | 0.369 / 10.18 | 0.234 / 9.64 |
| Energy | est. uJ / image, dense execution | 657.2 | 657.2 | 317.7 | 73.4 |
| Energy | est. uJ / image, ideal sparse | 657.2 | 75.9 | 317.7 | 73.4 |

Energy = MACs x 4.6 pJ + weights read once from DRAM x 640 pJ/word (Horowitz 2014, 45 nm). An order-of-magnitude estimate, not a measurement.
