# Lab 07 – Compression: pruning and distillation

```bash
pip install torch torchvision matplotlib numpy
python lab07_compression.py          # Tasks 1-5, ~45 min on a laptop CPU (downloads Fashion-MNIST to ./data)
python lab07_compression.py --quick  # 4-min smoke test on a 10k subset
python lab07_kd_seeds.py --seeds 1 2 3   # optional: repeat Task 4 over seeds (needs results/models/baseline.pt)
```

- `report.md` – write-up with results, analysis and the efficiency-pillar summary table
- `results/results.md` – every number the script measured; `results/*.json` – raw data
- `results/sparsity_curves.png`, `results/sparse_kernel_bench.png` – figures
- `run_log.txt`, `kd_log.txt` – console logs of the reported run

Latency is timed with 1 CPU thread; absolute values will differ on your machine, the ratios should not.
