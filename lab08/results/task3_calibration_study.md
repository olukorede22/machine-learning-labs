## task3_calibration_study

| calibration_set | input_min | input_max | test_accuracy |
|---|---|---|---|
| 500 random training images (correct) | -0.8102 | 2.023 | 0.8964 |
| 10 random training images | -0.8102 | 2.023 | 0.8954 |
| 500 images of ONE class only | -0.8102 | 2.023 | 0.8955 |
| 500 random-noise images | -4.59 | 4.629 | 0.8957 |
| 500 real images x0.1 (range too narrow) | -0.08102 | 0.2023 | 0.2982 |
| 500 real images x10 (range too wide) | -8.102 | 20.23 | 0.8834 |
| 500 blank (all-zero) images | 0 | 0 | 0.1 |

- Same model and same weights; only the data used to set the activation ranges changes.
- Calibration only decides the scale and zero-point of each activation. Any reasonable set of real images spans the same pixel range, so those rows are almost identical (differences of a few hundredths of a point are noise).
- If the calibration data does not look like real inputs, the ranges are wrong: too narrow and real values are clipped, too wide and the 256 levels are spread thinly over values that never occur, and blank data gives no usable range at all. Compare the last rows with the first.
