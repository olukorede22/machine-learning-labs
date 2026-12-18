# Lab 11 - Robust, secure and responsible AI

| Task | Script | Output (in `results/`) |
|---|---|---|
| 1 corruptions (noise, blur, brightness) | `lab11.py --tasks 1` | `task1_corruptions.png/.md/.csv` |
| 2 FGSM + adversarial training | `lab11.py --tasks 2` | `task2_fgsm.png`, `task2_fgsm.md`, `task2_tradeoff.md`, `task2_corruptions_adv_vs_baseline.png` |
| 3 fairness on Adult (sex, race) + reweighting | `lab11.py --tasks 3` | `task3_fairness.md`, `task3_summary.md`, `task3_fairness.png` |
| 4 model card | `lab11.py --tasks 4` | `model_card.md` (in the `lab11` folder) |
| 5 project hardening (GTSRB model) | `project/harden_project.py` | `project/results/hardening_report.md` and plots |

## Run (PowerShell, inside `machine-learning-labs\lab11`)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

python lab11.py --tasks 1 2 3          # about 10 minutes (3 adversarially trained models); Adult is downloaded the first time
python project/harden_project.py --analysis-only   # about 1 minute: corruption test + error slices of the GTSRB model
python project/harden_project.py       # + the fix (retrains the GTSRB model, about as long as in Lab 8)
python lab11.py --tasks 4              # model card (run it after 1, 2, 3 and 5)
```
Inputs taken from earlier labs (paths in `config.yaml` and `project/config.yaml`):
`..\lab08\models\baseline.pt`, `..\lab08\data` (Fashion-MNIST), `..\lab08\project\data\cache_32.npz` and
`..\lab08\project\results\baseline_model.pt` (GTSRB). If the Fashion-MNIST weights are missing, the baseline is re-trained with the Lab 8 recipe.

If the Adult download fails, download `adult.data` and `adult.test` from the UCI repository, or any csv with the same columns, and run
`python lab11.py --tasks 3 --adult-csv path\to\adult.csv`.

`--quick` runs a small smoke test and writes to `results_quick/` (numbers from it are not results).
