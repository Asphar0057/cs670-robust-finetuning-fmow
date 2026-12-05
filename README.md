# CS 670 Final Project: Robust Fine-Tuning on FMoW-WILDS

Compares fine-tuning strategies (FT, LP-FT, WiSE-FT) of CLIP ViT-B/16 on FMoW-WILDS under geographic and temporal distribution shift. This repo holds the CLIP half; the DINOv2 half is maintained separately.

## Layout
| Path | Contents |
|---|---|
| `clip_fmow/` | Pipeline (`clip_fmow.py`: prep / base / ft / wise / analyze), `run_full.sh`, usage README |
| `out/preds/` | Saved predictions (`.npz`) for every run and WiSE-FT alpha; every reported number is regenerated from these |
| `out/results/` | Output of `clip_fmow.py analyze` (tables, bootstrap CIs, per-region/year breakdowns, figures) |
| `report/` | LaTeX results section, figures, CSVs, `make_report_assets.py`, `reproducibility.md` |
| `logs/` | Logs from the full run |

Not tracked (too large): the FMoW-WILDS dataset (`data/`, ~50 GB), image caches (`out/cache/`, ~9 GB) and fine-tuned checkpoints (`out/ckpt/`, ~2.3 GB). Recreate them with the commands in `clip_fmow/README.md`.

See `report/reproducibility.md` for the exact environment and run settings.
