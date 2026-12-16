# Drift simulation (7 simulated days, real API calls)

500 requests/day; reference = 10,000 training images; alert if KS p < 0.01 or PSI > 0.2 (on per-image mean or std); model-card accuracy 0.8953.

| Day | Scenario | n | KS p (mean) | PSI (mean) | KS p (std) | PSI (std) | Alert | Alert streak | Accuracy | Retrain |
|---|---|---:|---:|---:|---:|---:|:--:|---:|---:|:--:|
| 2026-12-01 | clean | 500 | 2.99e-01 | 0.042 | 4.83e-01 | 0.029 | no | 0 | 0.894 | no |
| 2026-12-02 | clean | 500 | 1.10e-01 | 0.031 | 3.82e-01 | 0.024 | no | 0 | 0.898 | no |
| 2026-12-03 | mild shift | 500 | 2.95e-07 | 0.109 | 8.55e-01 | 0.019 | **YES** | 1 | 0.890 | no |
| 2026-12-04 | strong shift | 500 | 2.55e-111 | 2.888 | 1.25e-15 | 0.963 | **YES** | 2 | 0.556 | **YES** |
| 2026-12-05 | strong shift | 500 | 4.06e-96 | 2.913 | 1.82e-13 | 0.916 | **YES** | 3 | 0.528 | **YES** |
| 2026-12-06 | strong shift | 500 | 6.07e-111 | 2.969 | 2.55e-13 | 0.899 | **YES** | 4 | 0.576 | **YES** |
| 2026-12-07 | strong shift | 500 | 4.26e-108 | 2.919 | 2.39e-13 | 0.899 | **YES** | 5 | 0.552 | **YES** |

**Retraining trigger (both rules):** 2026-12-04 - accuracy 0.556 is more than 5 points below 0.895

**Drift rule alone (alert on 3 consecutive days, no labels needed):** 2026-12-05 - drift alert on 3 consecutive days
