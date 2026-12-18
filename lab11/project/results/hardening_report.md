# Project hardening report (GTSRB traffic-sign model)

Model: Lab 8 baseline `SignNet` (widths [32, 64, 128, 256]), test set 12630 images; clean accuracy **0.9454**.

## 1. Corruption test (before the fix)

| corruption | severity | accuracy | std |
|---|---|---|---|
| gaussian_noise | 0.0000 | 0.9454 | 0.0000 |
| gaussian_noise | 0.0500 | 0.7397 | 0.0009 |
| gaussian_noise | 0.1000 | 0.3910 | 0.0023 |
| gaussian_noise | 0.2000 | 0.0842 | 0.0009 |
| blur | 0.0000 | 0.9454 | 0.0000 |
| blur | 1.0000 | 0.8904 | 0.0000 |
| blur | 2.0000 | 0.5740 | 0.0000 |
| brightness | 0.5000 | 0.9151 | 0.0000 |
| brightness | 0.7500 | 0.9434 | 0.0000 |
| brightness | 1.0000 | 0.9454 | 0.0000 |
| brightness | 1.2500 | 0.9335 | 0.0000 |
| brightness | 1.5000 | 0.9171 | 0.0000 |

![corruptions](corruptions_baseline.png)

## 2. Error-slice analysis (before the fix)

Slices: sign family, single class, and image quartiles of brightness, contrast and sharpness (variance of the Laplacian; small originals that were upscaled to 32x32 are blurry and score low). `gap` = overall accuracy minus slice accuracy; `excess_errors` = errors above what the overall error rate would predict for that many images.

| slice_type | slice | n | accuracy | gap | excess_errors |
|---|---|---|---|---|---|
| class | 30 Beware of ice/snow | 150 | 0.2667 | 0.6788 | 101.8171 |
| class | 27 Pedestrians | 60 | 0.4833 | 0.4621 | 27.7268 |
| class | 0 Speed limit 20 | 60 | 0.5833 | 0.3621 | 21.7268 |
| class | 21 Double curve | 90 | 0.6667 | 0.2788 | 25.0903 |
| class | 39 Keep left | 90 | 0.7667 | 0.1788 | 16.0903 |
| class | 41 End of no passing | 60 | 0.8167 | 0.1288 | 7.7268 |
| class | 42 End of no passing (vehicles over 3.5 t) | 90 | 0.8333 | 0.1121 | 10.0903 |
| class | 17 No entry | 360 | 0.8361 | 0.1093 | 39.3610 |

Most frequent confusions:

| true | predicted | count | same_family |
|---|---|---|---|
| 30 Beware of ice/snow | 28 Children crossing | 42 | True |
| 30 Beware of ice/snow | 29 Bicycles crossing | 27 | True |
| 8 Speed limit 120 | 5 Speed limit 80 | 27 | True |
| 0 Speed limit 20 | 1 Speed limit 30 | 25 | True |
| 4 Speed limit 70 | 1 Speed limit 30 | 25 | True |
| 11 Right-of-way at next intersection | 30 Beware of ice/snow | 25 | True |
| 2 Speed limit 50 | 1 Speed limit 30 | 25 | True |
| 17 No entry | 2 Speed limit 50 | 23 | False |
| 9 No passing | 3 Speed limit 60 | 21 | False |
| 17 No entry | 9 No passing | 20 | True |

## 3. Most serious weakness

| weakness | kind | accuracy | gap |
|---|---|---|---|
| Gaussian noise sigma 0.2 | corruption | 0.0842 | 0.8612 |
| slice: 30 Beware of ice/snow | slice | 0.2667 | 0.6788 |
| slice: 27 Pedestrians | slice | 0.4833 | 0.4621 |
| blur radius 2 | corruption | 0.5740 | 0.3714 |
| slice: 0 Speed limit 20 | slice | 0.5833 | 0.3621 |
| slice: 21 Double curve | slice | 0.6667 | 0.2788 |
| slice: 39 Keep left | slice | 0.7667 | 0.1788 |
| slice: 41 End of no passing | slice | 0.8167 | 0.1288 |

Chosen (largest accuracy gap): **Gaussian noise sigma 0.2** - accuracy 0.0842, 86.1 points below clean.

## 4. Fix

Retrain from scratch with the Lab 8 recipe (15 epochs, same seed, same split) plus: **extra 'noise' augmentation on a random 25% of every batch** (corruption share 0.25, oversampling x3). Training time 342 s.

## 5. Before and after

| corruption | severity | accuracy_before | accuracy_after | change |
|---|---|---|---|---|
| gaussian_noise | 0.0000 | 0.9454 | 0.9241 | -0.0214 |
| gaussian_noise | 0.0500 | 0.7397 | 0.8963 | 0.1566 |
| gaussian_noise | 0.1000 | 0.3910 | 0.8425 | 0.4514 |
| gaussian_noise | 0.2000 | 0.0842 | 0.7119 | 0.6276 |
| blur | 0.0000 | 0.9454 | 0.9241 | -0.0214 |
| blur | 1.0000 | 0.8904 | 0.8755 | -0.0149 |
| blur | 2.0000 | 0.5740 | 0.6225 | 0.0485 |
| brightness | 0.5000 | 0.9151 | 0.8740 | -0.0412 |
| brightness | 0.7500 | 0.9434 | 0.9140 | -0.0294 |
| brightness | 1.0000 | 0.9454 | 0.9241 | -0.0214 |
| brightness | 1.2500 | 0.9335 | 0.9101 | -0.0234 |
| brightness | 1.5000 | 0.9171 | 0.8970 | -0.0201 |

![before-after](corruptions_before_after.png)


Weak metric (Gaussian noise sigma 0.2): 0.0842 -> **0.7119**; clean accuracy 0.9454 -> **0.9241**.

The fix is **not successful** by the rule in config.yaml (weak metric +1 points or more, clean accuracy at most 1 point lower): weak metric 0.0842 -> 0.7119 (+62.76 points), clean 0.9454 -> 0.9241 (-2.14 points).

Slice accuracies before and after (worst 15 before):

| slice_type | slice | n | accuracy_before | accuracy_after | change |
|---|---|---|---|---|---|
| class | 30 Beware of ice/snow | 150 | 0.2667 | 0.3733 | 0.1067 |
| class | 27 Pedestrians | 60 | 0.4833 | 0.5167 | 0.0333 |
| class | 0 Speed limit 20 | 60 | 0.5833 | 0.6000 | 0.0167 |
| class | 21 Double curve | 90 | 0.6667 | 0.6667 | 0.0000 |
| class | 39 Keep left | 90 | 0.7667 | 0.7111 | -0.0556 |
| class | 41 End of no passing | 60 | 0.8167 | 0.8833 | 0.0667 |
| class | 42 End of no passing (vehicles over 3.5 t) | 90 | 0.8333 | 0.7333 | -0.1000 |
| class | 17 No entry | 360 | 0.8361 | 0.8639 | 0.0278 |
| class | 16 Vehicles over 3.5 t prohibited | 150 | 0.8667 | 0.7600 | -0.1067 |
| class | 18 General caution | 390 | 0.8821 | 0.7949 | -0.0872 |
| class | 28 Children crossing | 150 | 0.8867 | 0.8600 | -0.0267 |
| sign family | danger (triangles) | 2790 | 0.8875 | 0.8609 | -0.0265 |
| class | 22 Bumpy road | 120 | 0.8917 | 0.8750 | -0.0167 |
| sharpness | sharpness Q1 (blurriest) | 3158 | 0.9085 | 0.8816 | -0.0269 |
| contrast | contrast Q1 (lowest) | 3158 | 0.9098 | 0.8889 | -0.0209 |

## Caveats

- One training run per model (seed fixed): differences below about 0.5 points are within run-to-run noise.
- The corruptions are synthetic; real fog, rain, motion blur or lens dirt were not tested.
- The test set was used for choosing the weakness and for the final comparison; the fix itself was trained and model-selected on the training/validation split only.