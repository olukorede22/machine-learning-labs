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

### Per-group metrics - sex, baseline

| group | n | actual_positive_rate | accuracy | positive_rate | TPR | FPR |
|---|---|---|---|---|---|---|
| Female | 4858 | 0.1093 | 0.9253 | 0.0790 | 0.5198 | 0.0250 |
| Male | 9795 | 0.3037 | 0.8159 | 0.2522 | 0.6121 | 0.0952 |

### Per-group metrics - sex, reweighted(sex)

| group | n | actual_positive_rate | accuracy | positive_rate | TPR | FPR |
|---|---|---|---|---|---|---|
| Female | 4858 | 0.1093 | 0.9144 | 0.1200 | 0.6573 | 0.0541 |
| Male | 9795 | 0.3037 | 0.8149 | 0.2124 | 0.5449 | 0.0673 |

### Per-group metrics - race, baseline

| group | n | actual_positive_rate | accuracy | positive_rate | TPR | FPR |
|---|---|---|---|---|---|---|
| Amer-Indian-Eskimo | 141 | 0.0922 | 0.9645 | 0.0567 | 0.6154 | 0.0000 |
| Asian-Pac-Islander | 435 | 0.2437 | 0.8184 | 0.2598 | 0.6604 | 0.1307 |
| Black | 1364 | 0.1254 | 0.9135 | 0.0887 | 0.5088 | 0.0285 |
| Other | 128 | 0.1172 | 0.8828 | 0.0781 | 0.3333 | 0.0442 |
| White | 12585 | 0.2544 | 0.8451 | 0.2068 | 0.6020 | 0.0719 |

### Per-group metrics - race, reweighted(race)

| group | n | actual_positive_rate | accuracy | positive_rate | TPR | FPR |
|---|---|---|---|---|---|---|
| Amer-Indian-Eskimo | 141 | 0.0922 | 0.9645 | 0.0567 | 0.6154 | 0.0000 |
| Asian-Pac-Islander | 435 | 0.2437 | 0.8253 | 0.2437 | 0.6415 | 0.1155 |
| Black | 1364 | 0.1254 | 0.9157 | 0.0909 | 0.5263 | 0.0285 |
| Other | 128 | 0.1172 | 0.8906 | 0.0859 | 0.4000 | 0.0442 |
| White | 12585 | 0.2544 | 0.8450 | 0.2044 | 0.5970 | 0.0704 |
