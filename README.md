# LC-MAF-HAR

PyTorch code for LC-MAF-HAR, a compact network for wearable human activity recognition when sensors may be missing. Each modality has its own temporal encoder, and the available modalities are combined by mask-aware fusion. The code also covers baselines with modality dropout, temperature scaling for the available sensors, and selective prediction.

## Files

| File | Purpose |
|---|---|
| `benchmark.ipynb` | Downloads and processes UCI HAR and WISDM, then runs the main benchmark |
| `lcmaf.py` | Models, subject-disjoint splits, missing-modality conditions, calibration, metrics |
| `train.py` | Trains and evaluates one model on one split |
| `train_sensorattn.py` | Masked sensor-attention baseline |
| `pamap2.py` | PAMAP2 processing, training, and calibration |
| `calibrate_available.py` | One temperature for each set of available sensors |
| `analyze*.py` | Summary tables and statistical tests |
| `run_all.sh` | Runs all controlled experiments |
| `optuna_best_params/` | Selected hyperparameters |

## Setup

```bash
pip install -r requirements.txt
```

## Data

The datasets are not included. All three are available from the UCI Machine Learning Repository.

- UCI HAR and WISDM: run `benchmark.ipynb` up to and including section 6. It writes `data/processed/*_processed.npz`.
- PAMAP2: download the archive, then run

```bash
python pamap2.py prepare path/to/pamap2.zip
```

## Usage

One run:

```bash
python train.py . wisdm lc_maf_har 42 tuned runs
```

The arguments are the project folder, dataset (`uci_har`, `wisdm`), model (`lc_maf_har`, `cnn1d`, `tcn`, `lstm`, `transformer`), seed, training variant, and output folder. Variants are `base` (no modality dropout), `md` (modality dropout), `mdt` (modality dropout and the tuned recipe), and `tuned` (LC-MAF-HAR). Use `train_sensorattn.py` with the model name `sensorattn` in the same way.

All controlled experiments (long; finished runs are skipped when restarted):

```bash
bash run_all.sh
```

Splits are generated from the seeds and are subject-disjoint. The device is chosen automatically (Apple GPU, CUDA, or CPU) and can be set with `HAR_DEVICE`. Results can differ slightly between devices.

## License

The code is released under the MIT License. The datasets have their own licenses.
