# Pretraining source under label scarcity: a controlled backbone benchmark on HAM10000

Code, data split and per-image predictions accompanying the anonymous submission.

## Contents
| Path | What |
|---|---|
| `HAM10000_Benchmark_v3.ipynb` | Full pipeline (Colab, A100): data loading, lesion-grouped split, Stage-1 LR screen, Stage-2 benchmark, bootstrap tests, linear probe, temperature scaling. |
| `splits_seed42.csv` | The fixed split used in every run: `isic_id`, `lesion_id`, `split` (train 8,194 / val 1,194 / test 2,332 images; no lesion in more than one partition). |
| `results/*.csv` | All run-level and aggregated results reported in the paper. |
| `results/test_predictions/*.npz` | Per-image test and validation posteriors/logits for all 144 Stage-2 runs (`y_prob`, `y_true`, `test_logits`, `val_prob`, `val_true`, `val_logits`, `isic_ids`, `val_ids`). |
| `make_tables.py` | Regenerates every number, table and the scaling figure in the paper from `results/`. |
| `make_samples.py` | Draws the class sample figure. |

## Data
Images and metadata are not redistributed. Download the HAM10000 (ViDIR) collection with its `metadata.csv` from the ISIC Archive (https://api.isic-archive.com/collections/212/, CC-BY-NC; 11,720 images in the version used here). The notebook expects them zipped as `ISIC-images.zip` (see `Config.DRIVE_ZIP_PATH`).

## Reproduce the paper's numbers
```
pip install numpy pandas matplotlib scipy
python make_tables.py
```
This writes `numbers.tex`, `tables/` and `figs/`. Image and lesion IDs come from `splits_seed42.csv`, so the ISIC download is not needed for this step. Significance tests use a paired lesion-cluster bootstrap computed from `results/test_predictions/`; `results/bootstrap_*.csv` are the notebook's image-level bootstrap and are not used for the paper. Re-running the benchmark itself requires the notebook and a GPU.
