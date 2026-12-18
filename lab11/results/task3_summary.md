## Task 3 - fairness summary (test set)

| attribute | model | intended_mitigation | accuracy | positive_rate | DPD | DPD_95ci | EOD | EOD_95ci |
|---|---|---|---|---|---|---|---|---|
| sex | baseline | False | 0.8522 | 0.1948 | 0.1731 | [0.162, 0.185] | 0.0923 | [0.066, 0.143] |
| sex | reweighted(sex) | True | 0.8479 | 0.1817 | 0.0923 | [0.082, 0.105] | 0.1124 | [0.061, 0.155] |
| sex | reweighted(race) | False | 0.8525 | 0.1925 | 0.1691 | [0.158, 0.181] | 0.0787 | [0.063, 0.129] |
| race | baseline | False | 0.8522 | 0.1948 | 0.2030 | [0.157, 0.256] | 0.3270 | [0.147, 0.625] |
| race | reweighted(sex) | False | 0.8479 | 0.1817 | 0.1892 | [0.144, 0.239] | 0.2799 | [0.131, 0.541] |
| race | reweighted(race) | True | 0.8525 | 0.1925 | 0.1869 | [0.139, 0.241] | 0.2415 | [0.115, 0.563] |

- Data: OpenML adult v2, 48842 rows; train 34189 / test 14653; model = logistic regression, sensitive attributes excluded from the inputs.
- DPD = max positive rate - min positive rate over groups; EOD = max(TPR range, FPR range). Intervals: bootstrap over the test set.
- Groups with fewer than 30 test samples are shown but not used for the max/min.
- sex: reweighting changes accuracy 0.8522 -> 0.8479 (-0.43 points), DPD 0.173 -> 0.092, EOD 0.092 -> 0.112.
- race: reweighting changes accuracy 0.8522 -> 0.8525 (+0.03 points), DPD 0.203 -> 0.187, EOD 0.327 -> 0.242.
