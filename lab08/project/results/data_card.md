# Data card: GTSRB (German Traffic Sign Recognition Benchmark)

## Source and use
- Source: official GTSRB benchmark, https://benchmark.ini.rub.de/ (downloaded with `torchvision.datasets.GTSRB`).
- Task: classify a cropped traffic-sign photo into one of 43 classes (project: compact classifier + distillation).
- License: released by the Institut für Neuroinformatik, Ruhr-Universität Bochum for use as a public benchmark; terms of use as stated on https://benchmark.ini.rub.de/ (checked on 2026-12-01). Used here for coursework only.
- Mode of this run: real GTSRB data.

## Size
- Train images: 26640; official test images: 12630; classes: 43.
- Physical signs (tracks) in train: 888, about 30 frames each.
- Original image side length: 25 to 243 px; all resized to 32x32.
- Class imbalance: 150 to 1500 train images per class (ratio 10.0x), so macro-F1 is reported next to accuracy.

## Splits (no leakage)
- Train/validation split is done by track (whole physical signs), validation fraction 0.2, seed 42.
  A random image split would put near-identical frames of the same sign in both sets and make validation look better than it is.
- Train 21360 images, validation 5280 images; the official test set (12630) is used once at the end.
- Normalisation uses TRAIN-only per-channel mean [0.3424, 0.3134, 0.3227] and std [0.2757, 0.2626, 0.2681].

## Validation checks
- 5 of 6 checks passed. Warnings:
  - train image count: 26640 (expected 39209)

## Reproducibility (SHA256 of the processed arrays)
- train_images: `87f1c0b68f90c37cc42b19739fd949a9f63efd0d807bf4a841b4b3037359ed71`
- validation_images: `130f963a140001b650357b720bf0963e1f2e20a32d31b3fbc11702ea5c29ba55`
- test_images: `994698ebb310443f5c982dda656033d0dce828f98b64cb8a8ae84a7b262265ef`
- Resizing is done by Pillow, so hashes can differ if a different Pillow version is used.

## Known limitations and risks
- German signs only; other countries use different signs, so the model will not generalise as is.
- Strong class imbalance and strong variation in lighting, blur and size.
- Training images come as tracks of near-duplicates, so effective sample size is smaller than the image count.
- No horizontal flips in augmentation: flipping changes the meaning of signs such as turn left / turn right.

## Privacy
- Photos are of road signs; some frames may contain parts of vehicles or road scenes, but no faces or personal data were identified in the benchmark documentation. Checked on 2026-12-01; individual images were not inspected for incidental people or number plates.
