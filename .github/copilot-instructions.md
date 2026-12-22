# Copilot instructions: wind-forecasting

Ultra-short-term (60 s horizon) wind forecasting for yaw control. This repo trains/tunes ML forecasters (Informer, Autoformer, Spacetimeformer, TACTiS-2) with GluonTS + PyTorch Lightning + Optuna. It is one of several sibling repos that work together:

- `wind-forecasting` (this repo): preprocessing, `DataModule`, ML tuning/training/testing, postprocessing metrics.
- `wind-hybrid-open-controller` ("whoc", `../wind-hybrid-open-controller`): statistical forecasters (SVR, Kalman, spatial filter, persistence), the `WindForecaster` wrapper, FLORIS case studies, and the SVR tune/train scripts (`whoc/wind_forecast/`).
- `boujuan/pytorch-transformer-ts`: model implementations (not vendored; installed into the env).
- `achenry/gluonts` (branch `mv_prob`): required GluonTS fork; upstream GluonTS will not work.

## Commands

Tests (pytest, run from repo root; there is no linter/build config):

```bash
python -m pytest tests -q
python -m pytest tests/test_critical_fixes.py -q                  # one file
python -m pytest tests/test_critical_fixes.py -q -k shuffle       # one test
python -m pytest wind_forecasting/postprocessing/tests -q
```

Main entry point is `wind_forecasting/run_scripts/run_model.py`:

```bash
python wind_forecasting/run_scripts/run_model.py --config <yaml> --mode {tune,train,test,dataset} \
  --model {informer,autoformer,spacetimeformer,tactis} [--use_tuned_parameters] \
  [--checkpoint <path|best|latest>] [--restart_tuning] [--single_gpu] [--override key=val ...]
```

Preprocessing: `python wind_forecasting/preprocessing/preprocessing_main.py --config <yaml> --reload_data --preprocess_data --regenerate_filters --multiprocessor cf`; HPC wrappers live in `wind_forecasting/preprocessing/scripts/` (`load_data.sh`, `preprocess_data_kestrel.sh`, `split_datasets.sh`).

## Architecture

Pipeline: raw data → `preprocessing/` (load, filter, normalize to Parquet; `filter_wind_components.py` applies the 30 s low-pass) → `DataModule` (`preprocessing/data_module.py`) builds train/val/test split Parquets → `pytorch_dataset.py` (`WindForecastingDataset` IterableDataset / `WindForecastingDatamodule`) → `run_model.py` dispatches by `--mode`:

- `tune`: `tuning/core.py` (`tune_model`) + `tuning/objective.py` (`MLTuningObjective`); helpers in `tuning/utils/`. Optuna storage is PostgreSQL/MySQL/SQLite, configured through `utils/optuna_storage.py` and `utils/optuna_config_utils.py`. Cross-mode Optuna code lives in `wind_forecasting/utils/`, tuning-only code in `tuning/utils/`.
- `train`: `--use_tuned_parameters` pulls best params via `utils/optuna_param_utils.py`; `train_scripts/extract_ckpt_hparams.py` pulls hyperparameters from a reference checkpoint instead.
- `test`: `testing.py`; outputs consumed by `postprocessing/` (deterministic/probabilistic metrics, conformal prediction, model comparison).

All behaviour is driven by one YAML per experiment/machine in `config/training/` (sections `experiment`, `logging`, `optuna`, `dataset`, `model.<name>`, `callbacks`, `trainer`; supports `${logging.optuna_dir}`-style substitution). `config/preprocessing/` holds the preprocessing YAMLs. Many near-duplicate configs exist per machine (aoifemac, juan, kestrel, storm) and data variant (smoothed/unsmoothed, pred length) — copy the closest one rather than editing a shared one.

## Conventions and gotchas

- Slurm scripts (`*_kestrel*.sh`, `*_storm*.sh`) are machine-specific. Never run long jobs on a login node; use `sbatch`. On Kestrel: account `mppoc`, env via `ml anaconda3; eval "$(mamba shell hook --shell bash)"; mamba activate wind_forecasting_env`; GPU partitions `gpu-h100` (≤2 d), `gpu-h100s` (≤4 h), `gpu-h100l` (>2 d); only the `standby` QOS (1-day max) is available. MPI scripts need `oneapi/2025.3.1 intel-oneapi-mpi/2021.17.2`, `I_MPI_PMI=pmi2`, and `srun --mpi=cray_shasta`.
- Prefer the `train_scripts/train_latest_configs_kestrel.sh` / `prepare_training_data_kestrel.sh` / `filter_wind_components_kestrel.sh` set for current Kestrel runs; most other scripts in `train_scripts/` are historical experiment runs.
- Future-known covariates must not leak realised future values (nacelle direction is persisted from the last observed value). Scalers must be fit on training data only and applied identically at train and test time. Keep these invariants when touching `pytorch_dataset.py` or the SVR/ML test path; `tests/test_critical_fixes.py` covers them.
- Tuning and training must read the training-sampler type from the same place (`tuning/utils/helpers.get_train_sampler_type`).
- ML forecast outputs hold several lead times per timestamp; filter to one lead time before lag/PSD analysis.
- Known unfixed issues: `--checkpoint best` can return the last epoch; `--mode test` in `run_model.py` crashes; forward-fill upsampling adds lag; the `context_length` fallback is in seconds, not steps.
- Ask before editing existing scripts when a new script or override flag would do; don't commit credentials (a DB password is currently in plain text in `train_autoformer_h100_1gpu.sh`).
- Simulation dt is 1 s; controller dt is 5 s; prediction horizon 60 s.
