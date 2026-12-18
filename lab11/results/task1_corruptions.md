## Task 1 - accuracy under corruptions (baseline CNN, 10,000 test images)

| corruption | severity | accuracy | std |
|---|---|---|---|
| gaussian_noise | 0.0000 | 0.8953 | 0.0000 |
| gaussian_noise | 0.0500 | 0.8837 | 0.0016 |
| gaussian_noise | 0.1000 | 0.8494 | 0.0014 |
| gaussian_noise | 0.2000 | 0.6467 | 0.0027 |
| blur | 0.0000 | 0.8953 | 0.0000 |
| blur | 1.0000 | 0.8192 | 0.0000 |
| blur | 2.0000 | 0.6029 | 0.0000 |
| brightness | 0.5000 | 0.8482 | 0.0000 |
| brightness | 0.7500 | 0.8908 | 0.0000 |
| brightness | 1.0000 | 0.8953 | 0.0000 |
| brightness | 1.2500 | 0.8905 | 0.0000 |
| brightness | 1.5000 | 0.8854 | 0.0000 |

- Clean test accuracy 0.8953 (the severity-0 / factor-1.0 rows equal it).
- Worst noise setting: severity 0.2 -> accuracy 0.6467 (24.9 points below clean).
- Worst blur setting: severity 2 -> accuracy 0.6029 (29.2 points below clean).
- Worst brightness setting: severity 0.5 -> accuracy 0.8482 (4.7 points below clean).
