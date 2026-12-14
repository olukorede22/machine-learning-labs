## task6_energy_carbon

| run | seconds | energy_Wh | CO2e_g | avg_power_W |
|---|---|---|---|---|
| training run (5 epochs, 55000 images) | 81.7 | 0.6681 | 0.3932 | 29.44 |
| inference run (100,000 predictions) | 24.45 | 0.1678 | 0.0988 | 24.71 |
| one inference (derived) | 0.0002445 | 1.678e-06 | 9.88e-07 | 24.71 |

- Break-even: the energy of 398,014 single-image predictions equals the energy of one training run. A deployed model that serves more predictions than that spends more energy on inference than it did on training (Reddi Ch. 18.3.4: for a widely used model, inference dominates over its lifetime).
- Training CO2e 0.393 g; 1,000,000 predictions would emit about 0.99 g.
- training: CodeCarbon power-measurement mode(s): ?, windows_emi; CPU power used 22.7 W (CPU model it identified: 11th Gen Intel(R) Core(TM) i7-1195G7 @ 2.90GHz).
- inference: CodeCarbon power-measurement mode(s): ?, windows_emi; CPU power used 29.7 W (CPU model it identified: 11th Gen Intel(R) Core(TM) i7-1195G7 @ 2.90GHz).
- WHY THESE ARE ESTIMATES: (1) CodeCarbon reads CPU power only where the hardware exposes it (RAPL on Linux/Intel); on most Windows laptops it falls back to a model based on the CPU's TDP and its load, not a power meter at the wall; (2) RAM power is a constant per GB, not measured; (3) the carbon factor is the national average grid intensity of POL, not the real mix at that hour; (4) it counts only this process's share of the CPU/RAM, not the screen, the power-supply losses, cooling or the idle baseline, and not the embodied carbon of making the laptop; (5) power is sampled every 1 s, so short runs are coarse; (6) background programs and turbo/thermal behaviour change the numbers between runs. Treat them as order-of-magnitude figures, not exact measurements.
