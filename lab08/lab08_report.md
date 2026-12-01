# Lab 8: Quantization and export

Olukorede Odeinde, student ID 74363. ML Systems Engineering.
Model: small CNN (20,490 parameters) and an MLP (235,146 parameters) on Fashion-MNIST, CPU only, seed 42.
All code is in `lab08.py`, settings in `config.yaml`, tables and plots in `results/`.

## Task 1: Manual quantization

I implemented symmetric quantization by hand (scale = max|W| / qmax, zero-point 0) for 8, 4 and 2 bits, with one scale per tensor and one scale per output channel. All three weight tensors of the CNN were quantized and dequantized again. Biases and activations stay fp32. The implementation was checked against `torch.quantize_per_tensor` and `torch.quantize_per_channel`.

| bits | scaling | test accuracy | drop vs fp32 (points) |
|---|---|---|---|
| 8 | per-tensor | 0.8961 | -0.08 |
| 8 | per-channel | 0.8957 | -0.04 |
| 4 | per-tensor | 0.8813 | 1.40 |
| 4 | per-channel | 0.8869 | 0.84 |
| 2 | per-tensor | 0.1354 | 75.99 |
| 2 | per-channel | 0.3558 | 53.95 |

fp32 baseline accuracy: 0.8953. The error tables and the plot are in `results/task1_*`.

**Discussion**
- **8 bits is lossless.** The "negative drops" are noise of a few hundredths of a point, not real gains.
- **4 bits costs about 1 point**, and per-channel scaling is clearly better (0.84 vs 1.40 points). Each output channel gets its own range, so one channel with large weights does not stretch the scale for all the others.
- **2 bits collapses.** Symmetric 2-bit quantization has only the levels -1, 0 and +1 (times the scale), which is ternary. Per-tensor gives 13.5%, close to chance (10%). Per-channel is better (35.6%) but still unusable without retraining. Going below 8 bits needs quantization-aware training.

## Task 2: Post-training dynamic quantization

`torch.quantization.quantize_dynamic` was applied to the CNN and to the MLP. Backend: onednn. (My PyTorch CPU build only has onednn. fbgemm is used on Intel/AMD and qnnpack on Apple Silicon.)

| model | accuracy | size (KB) | size ratio | latency (ms) | speedup |
|---|---|---|---|---|---|
| CNN fp32 | 0.8953 | 82.77 | 1.00 | 0.2155 | 1.00 |
| CNN dynamic int8 | 0.8964 | 37.51 | 2.21 | 0.2868 | 0.75 |
| MLP fp32 | 0.8788 | 921.2 | 1.00 | 0.0672 | 1.00 |
| MLP dynamic int8 | 0.8791 | 235.4 | 3.91 | 0.2008 | 0.33 |

Latency: batch size 1, 1 CPU thread, 1000 runs after 100 warm-up runs.

**Discussion**
- **Size.** Dynamic quantization only supports Linear and RNN layers. In the CNN only the final Linear layer (15,690 of 20,490 parameters) is quantized, so the file shrinks 2.2 times. The MLP is all Linear layers, so it shrinks about 3.9 times, close to the theoretical 4 times.
- **Accuracy** is unchanged in both models.
- **Speed.** Both models got slower, not faster. Activations are quantized on the fly at every call, and on layers this small that overhead is larger than the gain from int8 arithmetic. Dynamic quantization pays off for large Linear layers, mainly to save memory.

## Task 3: Post-training static quantization

The CNN was fused (conv + ReLU), wrapped with QuantStub/DeQuantStub, prepared, calibrated on 500 training images and converted to int8.

| model | accuracy | size (KB) | size ratio | latency (ms) | speedup |
|---|---|---|---|---|---|
| fp32 | 0.8953 | 82.77 | 1.00 | 0.2155 | 1.00 |
| static int8 | 0.8964 | 27.48 | 3.01 | 0.2344 | 0.92 |

**Calibration study.** Same model and weights; only the data that sets the activation ranges changes.

| calibration set | input min | input max | test accuracy |
|---|---|---|---|
| 500 random training images (correct) | -0.81 | 2.02 | 0.8964 |
| 10 random training images | -0.81 | 2.02 | 0.8954 |
| 500 images of one class only | -0.81 | 2.02 | 0.8955 |
| 500 random-noise images | -4.59 | 4.63 | 0.8957 |
| 500 real images x0.1 (range too narrow) | -0.08 | 0.20 | 0.2982 |
| 500 real images x10 (range too wide) | -8.10 | 20.23 | 0.8834 |
| 500 blank (all-zero) images | 0 | 0 | 0.1000 |

**Discussion**
- Static quantization makes the model 3 times smaller with no accuracy loss.
- Calibration only decides the scale and zero-point of each activation. Any set of real images covers the same pixel range, so 10 images, 500 images or a single class give practically the same accuracy (differences of about 0.1 point are noise). Fashion-MNIST is simple, so the choice of real images does not matter here. On a more varied dataset a single-class calibration set would be riskier.
- Calibration data that does not look like real inputs breaks the model. If the range is too narrow (x0.1) real values are clipped and accuracy falls to 29.8%. If it is too wide (x10) the 256 levels are spread thinly and accuracy drops by 1.3 points. Blank images give no usable range and the model is at chance (10%).
- Static int8 was slightly slower than fp32 here (0.92x). The model is so small that the quantize/dequantize steps cost more than the int8 arithmetic saves.

## Task 4: ONNX export

The baseline, pruned and distilled models were exported with `torch.onnx.export` (opset 17, dynamic batch axis). `onnx.checker` passed for all three. PyTorch and ONNX Runtime outputs were compared on 1000 test images.

| model | max abs diff | within 1e-4 | argmax agreement | ONNX size (KB) | PyTorch (ms) | ONNX Runtime (ms) | ORT speedup |
|---|---|---|---|---|---|---|---|
| baseline | 1.14e-05 | yes | 100% | 81.29 | 0.2155 | 0.0410 | 5.3x |
| pruned | 9.5e-06 | yes | 100% | 36.79 | 0.1140 | 0.0358 | 3.2x |
| distilled | 9.5e-06 | yes | 100% | 36.79 | 0.1296 | 0.0302 | 4.3x |

**Discussion.** The exported models agree with PyTorch to about 1e-5, well inside the required 1e-4, and predict the same class on all 1000 images. ONNX Runtime is 3-5 times faster than PyTorch eager mode on this CPU, mostly because it avoids Python and framework overhead on a tiny model. The ONNX files are about the same size as the PyTorch weights.

## Task 5: Variant comparison and deployment choices

Pruning removes 50% of the filters (L1-norm, structured) and fine-tunes for 3 epochs. Right after pruning, before fine-tuning, accuracy was only 0.7570, so fine-tuning is essential. Distillation trains the pruned architecture with loss = 0.3 x cross-entropy + 0.7 x T^2 x KL (T = 4) from the baseline as teacher.

| variant | params | accuracy | drop (pts) | size (KB) | size ratio | latency (ms) | speedup |
|---|---|---|---|---|---|---|---|
| baseline fp32 | 20,490 | 0.8953 | 0 | 82.77 | 1.00 | 0.2155 | 1.00 |
| pruned fp32 | 9,098 | 0.8874 | 0.79 | 38.33 | 2.16 | 0.1140 | 1.89 |
| distilled fp32 | 9,098 | 0.8864 | 0.89 | 38.33 | 2.16 | 0.1296 | 1.66 |
| dynamic int8 | 20,490 | 0.8964 | -0.11 | 37.51 | 2.21 | 0.2868 | 0.75 |
| static int8 | 20,490 | 0.8964 | -0.11 | 27.48 | 3.01 | 0.2344 | 0.92 |
| pruned + static int8 | 9,098 | 0.8887 | 0.66 | 15.91 | 5.20 | 0.2299 | 0.94 |
| distilled + static int8 | 9,098 | 0.8860 | 0.93 | 15.91 | 5.20 | 0.2168 | 0.99 |

Plots: `results/task5_variant_comparison.png`.

**Main findings**
- **Quantization saves size, not time, on this model.** It cuts the file 2-3 times with no accuracy loss, but int8 was not faster on this tiny model and CPU.
- **Pruning is what made it faster** (1.9x), because it reduces the amount of computation. It costs 0.8 points of accuracy.
- **Distillation did not help here.** The distilled model (0.8864) is no better than the plain pruned one (0.8874). The teacher is only the baseline (89.5%), so it has little extra knowledge to transfer. Differences below about 0.3 points are within noise.
- **Combining pruning and static quantization** gives the smallest model (15.91 KB, 5.2 times smaller) for a 0.66-point loss.

**Deployment choices (rule-based picks and my recommendation)**

| target | rule-based pick | my recommendation | reason |
|---|---|---|---|
| Cloud (accuracy first) | static int8 | fp32 baseline, served through ONNX Runtime | The 0.11-point gain of int8 is noise. Memory is not a constraint in the cloud, and ONNX Runtime is 5 times faster. |
| Edge (low latency, small accuracy loss) | baseline | pruned fp32, exported to ONNX | If latency matters more than 0.8 points of accuracy, pruning gives a 1.9x speedup. Use the baseline if accuracy is the priority. |
| Mobile (smallest within 1 point) | distilled + static int8 | pruned + static int8 | Same size (15.91 KB) as the distilled version and 0.27 points more accurate. The rule's choice between equal-size variants is arbitrary. Requires int8 support on the phone. |
| TinyML (small memory) | distilled + static int8 | pruned + static int8 | 5.2 times smaller than fp32 and int8 is the format microcontrollers typically need. |

**Limitations.** One seed and one small dataset (Fashion-MNIST), measured on a laptop CPU in a single thread. Small differences in accuracy (a few tenths of a point) and in latency (a few hundredths of a millisecond) are measurement noise. The int8 speed results may differ on hardware with dedicated int8 instructions.

---
## Task 6: Project milestone (GTSRB data pipeline and baseline)

**Project:** compact traffic-sign recognition with knowledge distillation (approved proposal).
**What this milestone delivers:** a reproducible data pipeline, a trained baseline (the student architecture trained *without* distillation) and a `metrics.json` that later stages will be compared against.
Code is in `project/` (`gtsrb_pipeline.py`, `config.yaml`). Outputs are in `project/results/`: `metrics.json`, `baseline_model.pt`, `data_card.md`, `per_class_metrics.csv`, `training_history.csv`.

### Data pipeline
1. **Ingest:** GTSRB is downloaded with torchvision and cached as 32x32 RGB arrays.
2. **Validate:** image counts, class range (43 classes) and image shapes are checked. One check raised a warning: the training archive contains **26,640** images, while my configuration (and the proposal, which quotes about 39,200) expected the full benchmark size of 39,209. The warning is recorded in `metrics.json` and `data_card.md`. The test set matches the expected 12,630 images. The pipeline works on exactly the files that were downloaded, so all numbers below refer to this 26,640-image training archive.
3. **Split by track:** GTSRB contains about 30 near-identical frames of each physical sign (a "track"). A random split would put almost identical frames in both train and validation and inflate the validation score. I therefore split by track: 20% of the tracks in each class go to validation. Result: **21,360 train / 5,280 validation / 12,630 test** images. The official test set is only used for the final numbers.
4. **Normalisation:** per-channel mean and std are computed on the training set only (mean 0.3424 / 0.3134 / 0.3227, std 0.2757 / 0.2626 / 0.2681) and then applied to all three splits.
5. **Augmentation (training only):** rotation up to 10 degrees, shift 10%, zoom 10%, brightness and contrast 20%. There are **no horizontal flips**, because flipping would change the meaning of left/right signs.
6. **Versioning:** each split is hashed (SHA-256) and the hashes are stored in `metrics.json`, so any change to the data is detectable:
   - train: `87f1c0b68f90c37cc42b19739fd949a9f63efd0d807bf4a841b4b3037359ed71`
   - validation: `130f963a140001b650357b720bf0963e1f2e20a32d31b3fbc11702ea5c29ba55`
   - test: `994698ebb310443f5c982dda656033d0dce828f98b64cb8a8ae84a7b262265ef`

### Baseline model
SignNet: 4 convolution blocks (widths 32, 64, 128, 256), **399,947 parameters**. Trained for 15 epochs with Adam (lr 0.001, cosine schedule, batch size 128, weight decay 1e-4), seed 42. The checkpoint with the best validation accuracy is kept. Training took 319 s on an 8-core CPU (PyTorch 2.15, CPU build).

### Results
| Metric | Validation | Test | Target | Met? |
|---|---|---|---|---|
| Accuracy | 95.32% | **94.54%** | at least 95% | **No** (0.46 points short) |
| Macro-F1 | 0.9399 | 0.9055 | (not set) | - |
| Latency (batch 1, 1 thread, median) | - | **1.16 ms** (p95 1.33 ms) | at most 50 ms | Yes |
| Model size | - | **1.54 MB** (1575 KB) | at most 5 MB | Yes |

### Interpretation
- **Accuracy target not met by the baseline.** The test accuracy is 94.54%, 0.46 points below the 95% target. I report this as it is. The baseline is the starting point, and the distilled student is the stage meant to close the gap.
- **Latency and size have a large margin:** the model is about 43 times faster than the limit and about 3 times smaller than the size limit. That leaves room to make the student larger or to add a quantization step later.
- **Overfitting:** training loss falls to 0.005, while validation accuracy stays at about 95.2-95.3% from epoch 10 on. Extra epochs will not help. Candidates for improvement are distillation from a larger teacher (the plan of the project), stronger augmentation and label smoothing.
- **Macro-F1 is lower than accuracy** (0.906 vs 0.945 on test). Rare classes are recognised worse than frequent ones. `per_class_metrics.csv` lists the weakest classes.
- **Validation is slightly more optimistic than test** (95.32% vs 94.54%), even with the track-based split. The official test set contains signs photographed under different conditions, which is a more realistic estimate of deployment performance, so I use the test number as the baseline for later stages.

### Limitations
- The training archive has 26,640 images, not 39,209 (see above), so results are not directly comparable with papers that use the full benchmark.
- Latency was measured on my laptop CPU in single-thread mode, not on the target device.
- `data_card.md` still has to be completed with the license and privacy statements before the final project submission.