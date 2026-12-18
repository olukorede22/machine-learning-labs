# Lab 11 – Robust, secure and responsible AI

**Student:** Olukorede Odeinde (74363) **Course:** ML Systems Engineering **Date:** 2026-12-18
**Repository:** https://github.com/olukorede22/machine-learning-labs (folder `lab11`)

**Setup:** Windows 11, Intel i7-1195G7 (CPU only), Python 3.11, PyTorch 2.16, scikit-learn 1.9.1. Fashion-MNIST models: the Lab 8 baseline CNN (conv16 – conv32 – linear). Project model: the Lab 8 GTSRB `SignNet` (399,947 parameters). Seed 42 everywhere. Every number below comes from `lab11/results/` and `lab11/project/results/`.

---

## Task 1 – Corrupted test data (15 pts)

The baseline CNN was tested on the 10,000 official test images. Corruptions are applied to pixels in [0, 1] and clipped back to [0, 1]. Noise is Gaussian with the given σ (mean ± std over 3 random draws, the std was at most 0.003); blur is a Gaussian blur with σ = radius; brightness multiplies the pixels by the factor. Plot: `results/task1_corruptions.png`.

| Corruption | Severity | Accuracy |
|---|---:|---:|
| none | – | **0.8953** |
| Gaussian noise σ | 0.05 | 0.8837 |
| | 0.10 | 0.8494 |
| | 0.20 | 0.6467 |
| Blur radius | 1 | 0.8192 |
| | 2 | 0.6029 |
| Brightness factor | 0.5 | 0.8482 |
| | 0.75 | 0.8908 |
| | 1.25 | 0.8905 |
| | 1.5 | 0.8854 |

- **Blur and noise hurt most:** radius 2 costs 29.2 points and σ = 0.2 costs 24.9 points. Both remove the fine edges and texture that separate the similar classes (shirt, T-shirt, pullover, coat).
- **Brightness is almost harmless:** even the worst setting (×0.5) costs only 4.7 points, and every factor between 0.75 and 1.5 costs 1 point or less. The model sees a 28×28 grayscale shape and was trained with a fixed normalisation, so a uniform change of contrast keeps the shape.
- Degradation is not linear: σ = 0.1 costs 4.6 points, σ = 0.2 costs 24.9 points. A test at one mild level would miss that cliff.

## Task 2 – FGSM attack and adversarial training (30 pts)

**Attack.** The gradient of the loss with respect to the input pixels is computed with autograd; `x_adv = clip(x + ε · sign(grad), 0, 1)`. The loss is summed over the batch so that the gradient of confident samples is not rounded to zero. Evaluated on all 10,000 test images for ε ∈ {0, 0.01, 0.02, 0.05, 0.1}.

**Defence.** For every batch, half of the images stay clean and the other half is replaced by FGSM examples with ε = 0.03 generated against the current model; one cross-entropy loss over the whole batch. Same recipe and number of epochs (5) as the baseline, so the comparison is fair. To show the trade-off as a curve I also trained models with ε_train = 0.01 and 0.1. Plot: `results/task2_fgsm.png` (left: accuracy against ε, right: clean against robust accuracy). The adversarially trained models under the Task 1 corruptions are in `results/task2_corruptions_adv_vs_baseline.png`.

| Model | ε_train | Clean | FGSM ε=0.03 | FGSM ε=0.05 | FGSM ε=0.1 | PGD-10 ε=0.03 | PGD-10 ε=0.1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | **0.8953** | 0.6180 | 0.4417 | 0.1586 | 0.5469 | 0.0373 |
| adversarial | 0.01 | 0.8915 | 0.7309 | 0.6041 | 0.2976 | 0.6975 | 0.1210 |
| **adversarial (required)** | **0.03** | **0.8790** | **0.7889** | 0.7172 | 0.5201 | 0.7751 | 0.3426 |
| adversarial | 0.10 | 0.8429 | 0.7938 | 0.7668 | 0.6969 | 0.7781 | 0.5664 |

Findings:

1. **The undefended model is very fragile.** A perturbation of at most 3% of the pixel range (invisible to a person) lowers accuracy from 0.895 to 0.618, and at ε = 0.1 only 15.9% of the images are still correct (PGD: 3.7%).
2. **Adversarial training with ε = 0.03 costs 1.63 points of clean accuracy and gains 17.09 points under FGSM at the same ε** (0.618 → 0.789). At ε = 0.1, which the model never saw in training, it keeps 0.520 against 0.159.
3. **The trade-off is monotonic.** Larger ε_train gives better robust and worse clean accuracy: clean −0.4 / −1.6 / −5.2 points for ε_train = 0.01 / 0.03 / 0.1. With ε_train = 0.03 most of the robustness at ε = 0.03 is already obtained (0.789 against 0.794 for ε_train = 0.1) for less than a third of the clean-accuracy cost, so 0.03 is the sensible operating point for this model.
4. **No sign of gradient masking.** FGSM is a one-step attack, and training only against it can produce a model that merely hides its gradient. The stronger 10-step PGD attack gives 0.775 at ε = 0.03 for the ε_train = 0.03 model, very close to its FGSM figure (0.789), and lower than FGSM as it should be. A masked model would show a large gap between the two. At ε = 0.1 the PGD accuracy (0.343) is clearly below FGSM (0.520), so FGSM overstates robustness at large ε.
5. Robustness is **specific to the training threat**: a model trained at ε = 0.03 still loses 36 points at ε = 0.1 (0.879 → 0.520), and a white-box attacker with a larger budget (or an optimised patch) is not covered. No certified guarantee exists. Adversarial training also costs training time (every batch needs an extra forward/backward pass for the attack).

## Task 3 – Fairness on the Adult dataset (20 pts)

**Data and model.** Adult census income (OpenML `adult`, version 2, 48,842 rows, 23.9% positives). Logistic regression on 10 features (age, workclass, education-num, marital-status, occupation, relationship, capital gain/loss, hours per week, native country; `fnlwgt` and the redundant `education` dropped). **Sex and race are not inputs; they are used only to evaluate.** Split 70/30 stratified by sex and label (train 34,189, test 14,653). Metrics are computed on the test set; the 95% intervals are bootstrap intervals (300 resamples). DPD = max positive rate − min positive rate; EOD = max(TPR range, FPR range); groups with fewer than 30 test samples would be ignored (none were).

**Per-group table, sex (baseline → reweighted):**

| Group | n | Actual positive rate | Accuracy | Positive rate | TPR | FPR |
|---|---:|---:|---|---|---|---|
| Female | 4,858 | 0.109 | 0.925 → 0.914 | 0.079 → 0.120 | 0.520 → 0.657 | 0.025 → 0.054 |
| Male | 9,795 | 0.304 | 0.816 → 0.815 | 0.252 → 0.212 | 0.612 → 0.545 | 0.095 → 0.067 |

**Per-group table, race (baseline):**

| Group | n | Actual positive rate | Accuracy | Positive rate | TPR | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Amer-Indian-Eskimo | 141 | 0.092 | 0.965 | 0.057 | 0.615 | 0.000 |
| Asian-Pac-Islander | 435 | 0.244 | 0.818 | 0.260 | 0.660 | 0.131 |
| Black | 1,364 | 0.125 | 0.914 | 0.089 | 0.509 | 0.029 |
| Other | 128 | 0.117 | 0.883 | 0.078 | 0.333 | 0.044 |
| White | 12,585 | 0.254 | 0.845 | 0.207 | 0.602 | 0.072 |

(The per-group tables for the reweighted race model are in `results/task3_fairness.md`.)

**Fairness summary (test set):**

| Attribute | Model | Accuracy | DPD [95% CI] | EOD [95% CI] |
|---|---|---:|---|---|
| sex | baseline | 0.8522 | 0.173 [0.162, 0.185] | 0.092 [0.066, 0.143] |
| sex | **reweighted (sex)** | 0.8479 | **0.092** [0.082, 0.105] | 0.112 [0.061, 0.155] |
| race | baseline | 0.8522 | 0.203 [0.157, 0.256] | 0.327 [0.147, 0.625] |
| race | **reweighted (race)** | 0.8525 | **0.187** [0.139, 0.241] | **0.242** [0.115, 0.563] |

**Mitigation: reweighting** (Kamiran & Calders). Every (group, label) cell of the training set gets the weight P(group) · P(label) / P(group, label), which makes group and label statistically independent in the weighted data; the model and the features are unchanged. Done separately for sex and for race.

Findings and the trade-off:

1. **Sex:** the baseline selects men 3.2 times as often as women (25.2% against 7.9%). Part of this is in the data (30.4% of the men and 10.9% of the women earn > 50K in the test set), but the model amplifies it. Reweighting halves the demographic parity difference (0.173 → 0.092) and costs 0.43 points of accuracy (0.8522 → 0.8479).
2. **Reweighting did not improve equalized odds for sex; the EOD went up from 0.092 to 0.112.** Looking at the groups: the FPR gap shrank from 0.070 to 0.013, but the TPR gap changed sign: women now have the higher TPR (0.657 against 0.545 for men), so the model over-corrected. The two intervals overlap strongly ([0.066, 0.143] and [0.061, 0.155]), so the change in EOD is not statistically established, but there is no evidence of improvement either. The reason is that reweighting targets independence between prediction and group (demographic parity), not equal error rates; the two criteria can only be met together when base rates are equal, which they are not here (0.109 against 0.304).
3. **Race:** DPD improves slightly (0.203 → 0.187) and EOD from 0.327 to 0.242 with no accuracy change (+0.03 points). **These race numbers are not reliable:** the smallest groups have 128–141 test samples and only about 13–15 of them are positive, so their TPRs rest on 13–15 people. The EOD interval is [0.115, 0.563], so the baseline and the mitigated value are statistically indistinguishable. Weights for tiny groups are also large and noisy.
4. **Excluding the attribute is not enough.** `relationship` (Husband/Wife) and `marital-status` encode sex almost directly, and occupation correlates with it, so a model without the column still produces a 17-point gap in positive rates.
5. **Limitations:** a 1994 US census sample, income as a proxy for "creditworthiness"-type decisions, binary sex, coarse race categories, and one model type. The choice of the fairness criterion (parity of selection against parity of errors) is a decision of values for the people affected, not something a script can make.

## Task 4 – Model card (10 pts)

`lab11/model_card.md` (generated by `python lab11.py --tasks 4` from the results of the other tasks, so the numbers always match). It documents the individual-project traffic-sign model in full (details, intended use and out-of-scope use, data, metrics, limitations, ethical considerations) and the Fashion-MNIST and Adult models in a shorter form. The most important statements:

- **Intended use:** research and teaching prototype for compact traffic-sign classification of cropped German signs. **Out of scope:** any safety-relevant use, other countries, full-scene detection, night, rain, snow, damaged signs.
- **Metrics:** clean test accuracy 0.9454 (macro-F1 0.9055) before hardening, 0.9241 after; the project target of 0.95 is not met by either version.
- **Ethics:** a wrong sign reading can cause harm, so it can never be the only source of information; drift monitoring (Lab 10); privacy of road images; the Adult model is explicitly not for decisions about people.

## Task 5 – Individual project hardening (30 pts)

**Model:** the Lab 8 GTSRB baseline (`SignNet`, 4 conv blocks, 43 classes), tested on the official 12,630 test images; clean accuracy **0.9454**. Full reports: `project/results/hardening_report.md` (final run) and `project/results_run1_aug_prob_0.5/hardening_report.md` (first run).

### 5.1 Corruption test (baseline)

| Corruption | Severity | Accuracy |
|---|---:|---:|
| Gaussian noise σ | 0.05 | 0.7397 |
| | 0.10 | 0.3910 |
| | 0.20 | **0.0842** |
| Blur radius | 1 | 0.8904 |
| | 2 | 0.5740 |
| Brightness factor | 0.5 | 0.9151 |
| | 1.5 | 0.9171 |

The project model is **far more fragile to noise than the Fashion-MNIST CNN**: σ = 0.05, a level that a real camera sensor can reach at night or at high gain, already costs 20.6 points, and σ = 0.2 reduces the accuracy to 8.4% (random guessing among 43 classes would give 2.3%). Brightness changes are harmless (≤ 3 points), blur radius 2 costs 37 points.

### 5.2 Error-slice analysis (baseline)

Slices: the five sign families, each of the 43 classes, and the quartiles of image brightness, contrast and sharpness (variance of the Laplacian; small originals that were upscaled to 32×32 look blurry and score low). Gap = overall accuracy − slice accuracy.

| Slice | n | Accuracy | Gap |
|---|---:|---:|---:|
| class 30 *Beware of ice/snow* | 150 | **0.267** | 0.679 |
| class 27 *Pedestrians* | 60 | 0.483 | 0.462 |
| class 0 *Speed limit 20* | 60 | 0.583 | 0.362 |
| class 21 *Double curve* | 90 | 0.667 | 0.279 |
| class 39 *Keep left* | 90 | 0.767 | 0.179 |
| sharpness Q1 (blurriest quarter) | 3,158 | 0.909 | 0.037 |
| contrast Q1 (lowest quarter) | 3,158 | 0.910 | 0.036 |

Most frequent confusions: *Beware of ice/snow* → *Children crossing* (42 images) and → *Bicycles crossing* (27); *Right-of-way at next intersection* → *Beware of ice/snow* (25); speed-limit signs with each other (120→80: 27; 20→30: 25; 70→30: 25; 50→30: 25). Class 30 alone accounts for 102 of the "excess" errors, more than any other slice. The dangerous kind of error is the speed-limit confusion, because the wrong number changes what the driver is told. Low-contrast and blurry images are about 3.5 points worse than average, a mild but systematic weakness.

### 5.3 Most serious weakness and fix

Candidates are the worst manual level of each corruption and every slice with enough images; the rule is the **largest accuracy gap**. The winner is **Gaussian noise σ = 0.2 (accuracy 0.084, a gap of 86.1 points)**, ahead of class 30 (67.9 points) and class 27 (46.2 points). Fix: retrain from scratch with the Lab 8 recipe (15 epochs, same seed and split) and add Gaussian noise (σ drawn uniformly from 0 to 0.2) to a random share of every training batch, on top of the existing augmentation.

I ran the fix twice, with a corruption share of 0.5 and of 0.25, to see how much of the trade-off is controlled by that setting:

| | Baseline | Run 1: share 0.50 | **Run 2: share 0.25 (final)** |
|---|---:|---:|---:|
| Clean accuracy | 0.9454 | 0.9131 (−3.24) | **0.9241 (−2.14)** |
| Noise σ = 0.05 | 0.7397 | 0.8887 | **0.8963** |
| Noise σ = 0.10 | 0.3910 | 0.8396 | **0.8425** |
| Noise σ = 0.20 (the weakness) | 0.0842 | 0.7236 (+63.94) | **0.7119 (+62.76)** |
| Blur radius 1 | 0.8904 | 0.8642 | 0.8755 |
| Blur radius 2 | 0.5740 | 0.6165 | 0.6225 |
| Brightness ×0.5 | 0.9151 | 0.8527 | 0.8740 |
| Brightness ×1.5 | 0.9171 | 0.8922 | 0.8970 |

Run 2 is the final model (`project/results/hardened_model.pt`): it keeps almost all of the noise robustness of run 1 (−1.2 points at σ = 0.2, higher at σ = 0.05) and recovers 1.1 points of clean accuracy. It also improves blur radius 2 by 4.9 points, although the fix did not target blur.

### 5.4 Verdict

- **The weakness is largely fixed:** at σ = 0.2 the accuracy rises from 0.084 to 0.712, at the realistic σ = 0.05 from 0.740 to 0.896.
- **It is not free, and by the acceptance rule I set beforehand the fix is "not successful"** (rule: the weak metric must improve by at least 1 point **and** clean accuracy may fall by at most 1 point; clean accuracy fell by 2.14 points in the final run and by 3.24 points in run 1). I report it as a clear gain in robustness for a 2-point cost in clean accuracy, and did not tune the rule or the settings until the check passed.
- **The side effects are uneven.** In the final run several classes got worse: *Vehicles over 3.5 t prohibited* (0.867 → 0.760, −10.7 points), *General caution* (−8.7), *End of no passing (vehicles over 3.5 t)* (−10.0), and the whole danger-triangle family (−2.7 points). Noise augmentation pushes the model toward coarse shape cues, which hurts the signs that differ by small interior details.
- **The real-world weaknesses from 5.2 were not fixed.** *Beware of ice/snow* moved from 0.267 to 0.373 only, *Pedestrians* from 0.483 to 0.517, *Speed limit 20* from 0.583 to 0.600. The automatic rule picked the synthetic corruption because its gap is the largest, but for a traffic-sign system the confusions between speed limits and the ice/snow sign are the more serious weakness. The next hardening step should be aimed at those: oversampling or class-balanced loss for classes 30, 27 and 0, and checking whether the 32×32 resolution is enough to separate the speed-limit digits.
- **The clean accuracy of 0.9241 is further from the project target (0.95) than the baseline (0.9454).** Knowledge distillation, the main method of the project, is the planned way to close that gap; the noise augmentation should be re-tested together with it.

**Caveats.** One training run per setting (fixed seed): differences below about 0.5 points are within run-to-run noise, so the class-level changes for classes with 60–150 test images (a single image is 0.7–1.7 points) must be read with care. The two runs were compared on the test set, so the choice of run 2 as final is slightly optimistic; the models themselves were trained and selected on the training/validation split only. Corruptions are synthetic; real fog, rain, motion blur or lens dirt were not tested.

## Task 6 – Commit (10 pts)

The `lab11` folder (code, `config.yaml`, results, the adversarially trained models in `models/`, the hardened model and both hardening reports, `model_card.md`, README) is committed to the repository. The optional bit-flip stretch task was not done.

## Reflection: robustness, security and responsibility

- **Robustness is a property of the threat model, not of the model.** The same Fashion-MNIST CNN is almost insensitive to brightness (−4.7 points at worst), moderately sensitive to noise (−25) and almost completely broken by a small adversarial perturbation (−74 points at ε = 0.1). The GTSRB model is fragile to noise at levels that real sensors produce. A single "accuracy" number hides all of this; the test has to be built from the conditions the system will meet.
- **Defences move the problem, they do not remove it.** Adversarial training bought robustness against the FGSM/PGD threat for a cost in clean accuracy and training time; noise augmentation bought noise robustness for a cost in clean accuracy and in specific classes. Both need a check that the fix did not break something else (error slices, per-class tables).
- **Fairness metrics disagree.** Reweighting repaired demographic parity for sex and did nothing for (or slightly worsened) equalized odds; measured on small groups, the race results cannot be trusted. Any claim about fairness needs the group sizes and intervals next to it.
- **Documentation is part of the model.** The model card forces the statements that the numbers alone do not make: what the model is for, what it must not be used for, and who is harmed if it fails.
