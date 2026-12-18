# Model card

This card documents the individual-project model (traffic-sign recognition, GTSRB) in section A, with the robustness work of Lab 11. Sections B and C document the two other models used in this lab.

## A. Traffic-sign classifier (individual project model)

### Model details

- Architecture: `SignNet`, 4 convolution blocks (widths [32, 64, 128, 256]), global average pooling, linear head, 43 classes; 399,947 parameters, 1575.0 KB; median latency 1.159 ms (batch 1, 1 CPU thread).
- Stage: baseline = student architecture trained without distillation; training: 15 epochs, Adam + cosine schedule, augmentation (rotation, shift, zoom, brightness, contrast; no flips), seed 42.
- Hardened version: extra 'noise' augmentation on a random 25% of every batch

### Intended use

- Intended: recognising the 43 German traffic-sign classes of GTSRB from a cropped, roughly centred sign image on a small device, as a research and teaching prototype for compact models (knowledge distillation project).
- Out of scope: any safety-relevant use (driver assistance, autonomous driving) without a much larger validation; signs of other countries; full-scene detection (the model classifies a crop, it does not find signs); night-time, heavy rain or snow, or damaged signs, which are not represented in the data.

### Data

- GTSRB (German Traffic Sign Recognition Benchmark): 21360 training, 5280 validation, 12630 test images, resized to 32x32 RGB. Training/validation split **by physical sign (track)** so the 30 frames of one sign never appear on both sides.
- Normalisation statistics from the training split only: mean [0.3424, 0.3134, 0.3227], std [0.2757, 0.2626, 0.2681].
- Known data limits: strong class imbalance (about 10x between the largest and smallest class), photos taken in Germany in daylight on roads, no demographic information (no personal data apart from incidental background).

### Metrics

- Clean test accuracy 0.9454 (macro-F1 0.9055) before hardening; targets from the proposal: accuracy >= 0.95, latency <= 50 ms, size <= 5 MB.
- After hardening: clean accuracy 0.9241 (before 0.9454).
- Most serious weakness found: **Gaussian noise sigma 0.2** (86.1 points below clean accuracy); accuracy there 0.0842 -> 0.7119 after the fix.
- Robustness (accuracy under the Lab 11 corruptions) and the error-slice table are in `project/results/hardening_report.md`.

### Limitations

- Accuracy drops under image noise, blur and strong brightness changes (numbers in the hardening report); the fix was tested on the corruptions listed in the manual, not on real fog, rain, motion blur, or lens dirt.
- Similar-looking classes (the speed-limit signs 20-120 km/h, danger signs with similar pictograms) are the typical errors; a wrong speed limit is a more serious error than a wrong class among rare signs.
- A single test set from the same distribution as the training data: no guarantee for other cameras, countries or sign designs. No uncertainty estimate is output; the softmax confidence is not calibrated.
- The model is not protected against deliberate attacks (adversarial stickers or patches); adversarial training was evaluated on the Fashion-MNIST model only (section B).

### Ethical considerations

- Safety: a wrong sign reading in a vehicle can cause harm. The model must not be the only source of information; it needs a fallback (map data, driver confirmation) and monitoring for drift (see Lab 10).
- Fairness: the data has no people as labels, so group fairness metrics do not apply directly, but performance differs by region/sign design and by lighting; deploying it in a country with different signs would silently fail.
- Privacy: images of roads can contain people and number plates; any collection of new data for retraining needs a data-protection review.
- Environment: training is small (minutes on a laptop CPU), which is part of the project's purpose (compact models).

## B. Fashion-MNIST CNN (tasks 1 and 2)

- Model: Lab 8 baseline CNN (conv16-conv32-linear, about 20 k parameters); 10 clothing classes; 28x28 grayscale; trained on 55,000 images; tested on the official 10,000.
- Intended use: teaching and benchmarking of robustness methods. Not for retail decisions on real products.
- Clean accuracy 0.8953; under FGSM eps 0.03 0.6180; adversarially trained model (eps 0.03): clean 0.8790, FGSM eps 0.03 0.7889.
- Limitations: sensitive to noise and blur beyond the tested levels; adversarial training was tested against FGSM and PGD-10 only (white-box); no certified robustness.
- Ethical considerations: low risk; the dataset contains product images only, no people.

## C. Income classifier on Adult (task 3)

- Model: logistic regression on the Adult census-income data (48842 rows, source: OpenML adult v2); predicts whether income exceeds 50,000 USD/year. Sex and race are **not** inputs; they are used only to evaluate fairness.
- Intended use: demonstration of fairness measurement and mitigation. **Not** for credit, hiring, insurance, housing or any decision about people: the data is from the 1994 US census, the label is a proxy for income, and the groups are coarse.
- sex: baseline accuracy 0.8522, demographic parity difference 0.173 [0.162, 0.185], equalized-odds difference 0.092 [0.066, 0.143]; with reweighting: accuracy 0.8479, DPD 0.092 [0.082, 0.105], EOD 0.112 [0.061, 0.155].
- race: baseline accuracy 0.8522, demographic parity difference 0.203 [0.157, 0.256], equalized-odds difference 0.327 [0.147, 0.625]; with reweighting: accuracy 0.8525, DPD 0.187 [0.139, 0.241], EOD 0.242 [0.115, 0.563].
- Limitations: other features (relationship, marital status, occupation) are proxies for sex, so excluding the attribute does not remove the effect; small race groups give wide intervals; reweighting trades some accuracy for a smaller gap and does not guarantee equal error rates.
- Ethical considerations: the differences measured reflect the data (historical pay gaps), not a property of the people; a model that copies them would repeat the inequality. Fairness metrics can conflict with each other and with accuracy; the choice of metric is a decision for the people affected and the responsible organisation, not a technical default.
