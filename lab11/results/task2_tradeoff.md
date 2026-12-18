## Task 2 - clean vs robust accuracy trade-off

| model | train_eps | clean_acc | FGSM@0.03 | FGSM@0.05 | FGSM@0.1 | PGD10@0.03 | PGD10@0.1 |
|---|---|---|---|---|---|---|---|
| baseline | 0.0000 | 0.8953 | 0.6180 | 0.4417 | 0.1586 | 0.5469 | 0.0373 |
| adv_eps0.01 | 0.0100 | 0.8915 | 0.7309 | 0.6041 | 0.2976 | 0.6975 | 0.1210 |
| adv_eps0.03 | 0.0300 | 0.8790 | 0.7889 | 0.7172 | 0.5201 | 0.7751 | 0.3426 |
| adv_eps0.1 | 0.1000 | 0.8429 | 0.7938 | 0.7668 | 0.6969 | 0.7781 | 0.5664 |

- Adversarial training (eps 0.03) changes clean accuracy by -1.63 points and FGSM@0.03 accuracy by +17.09 points (0.6180 -> 0.7889).
- Under the stronger PGD-10 attack at eps 0.03 the adversarially trained model keeps 0.7751 (baseline 0.5469). If this were close to 0 while FGSM looked good, the defence would only hide the gradient.
