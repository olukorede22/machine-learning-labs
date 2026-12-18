## Task 2 - accuracy under FGSM, by epsilon

| epsilon | baseline | adv_eps0.03 | adv_eps0.01 | adv_eps0.1 |
|---|---|---|---|---|
| 0.0000 | 0.8953 | 0.8790 | 0.8915 | 0.8429 |
| 0.0100 | 0.8133 | 0.8479 | 0.8442 | 0.8249 |
| 0.0200 | 0.7149 | 0.8200 | 0.7883 | 0.8080 |
| 0.0500 | 0.4417 | 0.7172 | 0.6041 | 0.7668 |
| 0.1000 | 0.1586 | 0.5201 | 0.2976 | 0.6969 |

- Baseline: 0.8953 clean -> 0.1586 at epsilon 0.1 (an epsilon of 0.1 changes each pixel by at most 10% of the range).
- Adversarially trained (eps 0.03): 0.8790 clean -> 0.5201 at epsilon 0.1.
