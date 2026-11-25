# Lab 7: Compression, pruning and distillation

**Dataset:** Fashion-MNIST (60k train / 10k test) · **Framework:** PyTorch 2.x, CPU only
**Code:** `lab07_compression.py` (Tasks 1–5), `lab07_kd_seeds.py` (repeats Task 4 over several seeds)
**Raw outputs:** `results/` (`results.md`, JSON per task, `sparsity_curves.png`, `sparse_kernel_bench.png`)

Latency is the median wall-clock time of a forward pass with **1 CPU thread**, after warm-up. Every model was timed again at the end in 5 interleaved rounds, so slow drift on the machine affects all models equally. Absolute times depend on the CPU; the ratios between models are what matter. The test set was used only for reporting, never for tuning.

---

## 1. Oversized baseline CNN [15]

`conv(16) → conv(32) → pool → conv(64) → pool → fc(300) → fc(10)`, ReLU, dropout 0.25, Adam lr 1e-3, batch 128, 8 epochs.

| test acc | parameters | size (fp32 `.pt`) | MACs / image | latency bs=1 | latency bs=64 |
|---|---|---|---|---|---|
| **92.55 %** | **967,406** | 3,783 KB | 8.28 M | 0.78 ms | 21.8 ms |

The network is deliberately oversized. **97 % of its parameters (940,800) are in `fc1`**, but most of its compute is in the convolutions: `conv2` and `conv3` account for about 7.2 M of the 8.3 M MACs. So parameters and compute are concentrated in different layers, and that turns out to explain most of what follows.

## 2. Magnitude pruning [35]

**Unstructured.** Rank `|w|` for every conv/linear weight (biases are kept), then zero the smallest fraction.
- *Global:* one threshold across all layers.
- *Per-layer:* the same fraction removed in each layer.

The mask is fixed. During fine-tuning (3 epochs, Adam lr 5e-4), gradients of pruned weights are zeroed and the mask is re-applied after every step, so pruned weights stay exactly 0.

**Structured.** In each conv layer, remove the 10 / 25 / 50 % of filters with the smallest L2 norm. The network is then **physically rebuilt** with fewer channels: the next layer's input channels are sliced to match, and for `conv3` the matching 49-column blocks of `fc1` are sliced too. Each result is a genuinely smaller dense model, which is then fine-tuned for 3 epochs.

![sparsity curves](results/sparsity_curves.png)

| sparsity | global, before FT | **global, after FT** | layer, before FT | **layer, after FT** |
|---|---|---|---|---|
| 0 | 92.55 | 92.55 | 92.55 | 92.55 |
| 0.25 | 92.53 | **92.99** | 92.29 | **93.17** |
| 0.50 | 92.47 | **93.12** | 90.54 | **93.07** |
| 0.75 | 91.73 | **93.24** | 73.38 | **92.66** |
| 0.90 | 82.20 | **92.85** | 44.70 | **90.77** |
| 0.95 | 69.47 | **92.40** | 16.46 | **86.24** |

| filters removed | widths | params | before FT | **after FT** | lat bs=64 | speed-up |
|---|---|---|---|---|---|---|
| 10 % | 14, 29, 58 | 874,929 | 91.97 | **92.85** | 19.8 ms | 1.10× |
| 25 % | 12, 24, 48 | 722,062 | 87.28 | **92.96** | 16.7 ms | 1.31× |
| 50 % | 8, 16, 32 | 479,598 | 83.14 | **92.67** | 10.2 ms | **2.14×** |

**Observations**
- **The baseline is heavily over-parameterised.** After fine-tuning, global pruning keeps accuracy at or above baseline up to 95 % sparsity (92.40 % with only 48.8k non-zero weights). The small gains at 25–75 % (+0.4 to +0.7 pp) are most likely the extra 3 epochs of training plus a regularising effect. They are not a reason to believe pruning makes the model better.
- **Global beats per-layer at high sparsity** (92.85 vs 90.77 at 90 %; 92.40 vs 86.24 at 95 %). The global threshold decides for itself where the redundancy is. At 90 % it removes 90.7 % of `fc1` but only 11 % of `conv1` and 57–65 % of `conv2` and `conv3`. Per-layer pruning forces 90 % out of the tiny, information-dense `conv1` (144 weights), which is why it collapses to 16 % before fine-tuning.
- **Fine-tuning does most of the recovery.** Before fine-tuning, global 95 % sits at 69 % and layer-wise 95 % at 16 %. Three masked epochs bring them back to 92.4 % and 86.2 %.
- **Structured pruning is harsher per removed weight, but cheaper to run.** Removing half the filters drops accuracy to 83 % before fine-tuning, yet after fine-tuning it is within 0.1 pp of baseline. It is the only pruning method here that actually reduces latency (see Task 3).

## 3. Latency, size, and why unstructured sparsity rarely speeds up CPU inference [15]

**Measured latency (median, 1 thread)**

| model | non-zero weights | lat bs=1 | lat bs=64 |
|---|---|---|---|
| baseline | 967k | 0.78 ms | 21.8 ms |
| global 50 % | 484k | 0.72 ms | 19.2 ms |
| global 90 % | 97k | 0.78 ms | 22.2 ms |
| global 95 % | 49k | 0.74 ms | 22.1 ms |
| structured −50 % filters | 480k | **0.37 ms** | **10.2 ms** |

Unstructured pruning, even at 95 %, leaves latency **unchanged within measurement noise** (about ±5 % between repeated runs). Structured pruning halves it.

**On-disk size**

| sparsity | dense fp32 `.pt` | CSR (fp32 values + int32 indices) | gzip of dense |
|---|---|---|---|
| 0 | 3,783 KB | 7,564 KB (2× larger!) | 3,523 KB |
| 0.50 | 3,783 KB | 3,787 KB (break-even) | 2,073 KB |
| 0.75 | 3,783 KB | 1,898 KB | 1,207 KB |
| 0.90 | 3,783 KB | **765 KB (−80 %)** | 644 KB |
| 0.95 | 3,783 KB | **387 KB (−90 %)** | 435 KB |

A dense file does not shrink at all, because zeros take 4 bytes like any other number. CSR stores a 4-byte value **and** a 4-byte column index for each non-zero, so it only breaks even at 50 % sparsity and pays off beyond that. A plain gzip of the dense file captures most of the saving too. **Storage reduction is real; speed reduction is not automatic.**

**Dense vs sparse kernel (`fc1`, 300 × 3136)**

![sparse kernel benchmark](results/sparse_kernel_bench.png)

| sparsity | dense bs=1 | CSR bs=1 | dense bs=64 | CSR bs=64 |
|---|---|---|---|---|
| 0 | 171 µs | 1,933 µs | 943 µs | 2,992 µs |
| 0.50 | 155 µs | 912 µs | 998 µs | 1,681 µs |
| 0.75 | 158 µs | 601 µs | 965 µs | 895 µs |
| 0.90 | 147 µs | 140 µs | 986 µs | 417 µs |
| 0.95 | 163 µs | 63 µs | 990 µs | 195 µs |

The dense kernel's time is flat: it multiplies the zeros anyway. The CSR kernel is **11× slower than dense at 0 % sparsity**. It only breaks even at about **75 % (bs=64) and 90 % (bs=1)**, and it wins clearly only at 95 %.

**Why unstructured sparsity rarely speeds up dense CPU kernels**
1. **Dense kernels skip nothing.** A BLAS GEMM or a conv kernel (oneDNN) runs every multiply-accumulate in fixed SIMD blocks of 8–16 floats. A zero is just another operand, so masked weights still cost exactly as much as before.
2. **Sparse formats add overhead to every non-zero.** Each non-zero needs an index read and an indirect, irregular gather of the input. That breaks SIMD vectorisation, hardware prefetching and cache blocking. A sparse kernel does fewer FLOPs, but each one is far more expensive, so it needs very high sparsity (here ≥ 75–90 %) just to break even.
3. **The pruned weights are not where the time goes.** Global pruning removed 90 % of `fc1`, which holds 97 % of the parameters but only about 11 % of the MACs. The convolutions, which dominate compute, kept 35–89 % of their weights. Even a perfect sparse `fc1` would remove only a small slice of total latency. Amdahl's law applies.
4. **Small batches are memory- and overhead-bound.** At bs=1 the forward pass is about 0.75 ms, much of it framework overhead, activation memory traffic and the convs. Weight arithmetic in the FC layer is not the bottleneck.
5. **The hardware that does help needs regular patterns.** Real speed-ups need structured or semi-structured sparsity, such as removed filters/channels (as in Task 2b) or NVIDIA's 2:4 sparse tensor cores, so that the dense kernel itself becomes smaller.

## 4. Knowledge distillation [30]

- **Teacher:** the 967k baseline (frozen; its logits are computed once, since there is no augmentation).
- **Student:** the same CNN family at half the conv width, `conv(8) → conv(16) → pool → conv(32) → pool → fc(60) → fc(10)`, **100,638 parameters**.
- **Loss:** `L = α·CE(student, y) + (1 − α)·T²·KL`, with T = 4 and α = 0.5.
- **KL direction:** the KL term is implemented as `F.kl_div(log_softmax(s/T), softmax(t/T))`, which computes KL(p_teacher ‖ p_student), the standard Hinton et al. direction. The lab manual writes the arguments in the opposite order. Both terms are zero exactly when the student matches the teacher, but the Hinton form is the one with the well-known soft-target gradient `(p_s − p_t)/T`.
- **Fair comparison:** both students use identical initial weights, optimiser, batch order and 8 epochs. The only difference is the loss.

| model | test acc | params | size | MACs / img | lat bs=1 | lat bs=64 | train time |
|---|---|---|---|---|---|---|---|
| teacher (baseline) | 92.55 % | 967,406 | 3,783 KB | 8.28 M | 0.78 ms | 21.8 ms | 239 s |
| student, no teacher | 90.81 % | 100,638 | 397 KB | 1.96 M | 0.22 ms | 9.3 ms | 96 s |
| student, KD | 90.61 % | 100,638 | 397 KB | 1.96 M | 0.23 ms | 9.6 ms | 97 s (+ teacher pass) |

**Is the gap real?** One seed is not evidence, so `lab07_kd_seeds.py` repeated both students on three more seeds, each pair with the same initialisation and batch order:

| seed | plain student | KD student | KD − plain |
|---|---|---|---|
| 42 (main run) | 90.81 % | 90.61 % | −0.20 pp |
| 1 | 90.98 % | 90.76 % | −0.22 pp |
| 2 | 91.14 % | 90.84 % | −0.30 pp |
| 3 | 90.89 % | 90.76 % | −0.13 pp |
| **mean ± std (4 seeds)** | **90.96 ± 0.14 %** | **90.74 ± 0.10 %** | **−0.21 ± 0.07 pp** |

**Finding:** with the prescribed T = 4 and α = 0.5, distillation did **not** improve this student. It was consistently about 0.2 pp *worse*, with the same sign on all 4 seeds. Size, MACs and latency are identical by construction, because KD changes only how the student is trained, not what it is. Likely reasons:
- **There is little dark knowledge to transfer.** The teacher is only about 1.6 pp better than the student, and on Fashion-MNIST its softened outputs mostly encode class similarities (shirt / T-shirt / pullover / coat) that the student already picks up from the labels.
- **The student is under-fitting, not over-fitting.** Its final training loss is about 0.23 even with dropout. KD's main benefit is regularisation through soft targets, which helps a student that over-fits. Here, giving only half the weight (α = 0.5) to the hard-label CE signal costs some fit to the labels.
- **8 epochs is a short schedule for KD.** Soft-target matching at T = 4 converges more slowly. The KD student was still improving at epoch 8, as the per-epoch log in `run_log.txt` shows.

The student itself is still a strong result: **90.6–91.0 % accuracy with 9.6× fewer parameters, 4.2× fewer MACs and 3.3× lower bs=1 latency than the teacher.** Most of that efficiency comes from the compact architecture, not from the distillation loss. Natural next experiments would be a larger α (for example 0.9), a lower T (2), or a longer schedule.

## 5. Summary by the Chapter 9 efficiency pillars [20]

| pillar | metric | Baseline | Global 90 % unstructured | Structured −50 % filters | KD student |
|---|---|---|---|---|---|
| **Data** | training samples processed (incl. teacher training / fine-tuning) | 480k | 660k | 660k | 960k (480k teacher + 480k student) |
| **Data** | extra labelled data needed | none | none | none | none; teacher soft targets act as richer labels |
| **Model** | test accuracy | 92.55 % | **92.85 %** | 92.67 % | 90.61 % |
| **Model** | params (non-zero) | 967k (967k) | 967k (**97k**) | 480k (480k) | **101k (101k)** |
| **Model** | smallest on-disk size | 3,783 KB | 765 KB (CSR) | 1,877 KB | **397 KB** |
| **Compute** | MACs / image, dense kernels | 8.28 M | 8.28 M | 2.34 M | **1.96 M** |
| **Compute** | MACs / image, ideal sparse kernel | 8.28 M | 2.98 M | 2.34 M | 1.96 M |
| **Compute** | measured latency bs=1 / bs=64 | 0.78 / 21.8 ms | 0.78 / 22.2 ms (**no gain**) | 0.37 / 10.2 ms | **0.23 / 9.6 ms** |
| **Energy** | est. µJ / image, dense execution | 657 | 657 | 318 | **73** |
| **Energy** | est. µJ / image, ideal sparse hardware | 657 | 76 | 318 | 73 |

*Energy is an order-of-magnitude model, not a measurement:* MACs × 4.6 pJ (fp32 multiply + add) plus each stored weight read once from DRAM × 640 pJ (Horowitz, ISSCC 2014, 45 nm). Because DRAM access costs about 140× more than a MAC, **energy here is dominated by how many weights must be fetched**. That is why the 100k student and an ideally executed 90 %-sparse model come out similar, while on dense hardware the sparse model saves nothing.

## Conclusion

- **Unstructured magnitude pruning is a storage technique, not a speed technique, on commodity CPUs.** With a global threshold and 3 epochs of masked fine-tuning, 90–95 % of weights can be removed with no accuracy loss (92.85 % / 92.40 % vs 92.55 %), and the CSR file shrinks by 80–90 %. Latency, however, does not move. Dense kernels still multiply the zeros, and a CSR kernel is up to 11× slower until sparsity passes about 75–90 %. Global pruning clearly beats per-layer pruning because it leaves the small, sensitive conv layers mostly intact.
- **Structured pruning gives real speed-ups.** Removing half the conv filters by L2 norm gave a 2.1× faster model with 50 % fewer parameters at 92.67 % accuracy, because the result is still a dense network that standard kernels run efficiently.
- **Distillation gives the most efficient model overall:** 9.6× fewer parameters, 4.2× fewer MACs, 3.3× lower bs=1 latency and about 9× lower estimated energy than the teacher, for about 1.9 pp less accuracy. With the prescribed T = 4 and α = 0.5, however, the distillation loss itself gave no benefit: −0.21 ± 0.07 pp vs the same student trained on labels alone, over 4 seeds. The efficiency comes from the compact architecture. For this easy dataset and a student this close to the teacher, KD is not worth the extra cost of training and running the teacher.
- **Recommendation:** use unstructured pruning when the bottleneck is storage or download size, structured pruning when an existing model must run faster on standard hardware, and a distilled compact student when designing for deployment from scratch. These methods also combine: a distilled student can be pruned structurally afterwards.
