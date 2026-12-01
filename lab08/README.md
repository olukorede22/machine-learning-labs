# Lab 8: Quantization and export

Individual work. Python 3.11+ (tested with PyTorch 2.14). All settings are in `config.yaml`.

## Run

```
pip install -r requirements.txt
python lab08.py --quick        # about 1 minute, checks that everything works
python lab08.py                # full run: tasks 1-5, writes results/ and results/summary.md
```

Single task: `python lab08.py --task manual|dynamic|static|onnx|compare`.
Trained weights are saved in `models/` and reused; `--retrain` trains them again.

| Task | What it does | Output (in `results/`) |
|---|---|---|
| 1 | Manual symmetric int8/int4/int2 quantization, per-tensor vs per-channel | `task1_*` tables, `task1_manual_quantization.png` |
| 2 | Post-training dynamic quantization (backend: fbgemm on Intel/AMD, qnnpack on Apple Silicon) | `task2_dynamic_quantization.*` |
| 3 | Static quantization, 500 calibration images, calibration-set study | `task3_*` tables |
| 4 | ONNX export, agreement check (< 1e-4), ONNX Runtime latency | `task4_onnx_export.*`, `onnx/*.onnx` |
| 5 | Baseline, pruned, distilled, dynamic, static, pruned+quant, distilled+quant; plots; deployment picks | `task5_variant_comparison.*` and `.png` |
| 6 | Project milestone (GTSRB data pipeline, baseline model, `metrics.json`) | `project/` (see below) |

## Task 6: project milestone (`project/`)

```
cd project
python gtsrb_pipeline.py --quick     # smoke test
python gtsrb_pipeline.py             # full run; downloads GTSRB (about 300 MB) the first time
```

Writes `results/metrics.json`, `results/baseline_model.pt`, `results/data_card.md`,
`results/per_class_metrics.csv` and `results/training_history.csv`.
The baseline is the student architecture trained without distillation. The train/validation split is
done by track (physical sign) so near-identical frames never appear in both sets.
