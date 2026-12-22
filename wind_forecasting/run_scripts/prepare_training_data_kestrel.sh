#!/bin/bash
#SBATCH --job-name=prepare_training_data
#SBATCH --account=mppoc
#SBATCH --partition=standard
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --output=%x_%j.out

# Build the train-ready data and train/val/test split files for the GPU models on a CPU node, so the
# GPU training jobs only load them (run_pipeline_ml_gpu_kestrel.sh refuses to train without them).
# Uses train_latest_configs_kestrel.sh PREPARE_DATA=1 PREPARE_INLINE=1: generates the Kestrel configs,
# then runs run_model.py --mode dataset once per distinct dataset variant, all in parallel in this
# job (informer/autoformer/spacetimeformer share one variant, TACTiS's is denormalized). Variants
# whose files already exist are skipped.
#
# Usage (CPU machine):
#   sbatch prepare_training_data_kestrel.sh                 # all four models, filtered (lpf30s) data
#   sbatch prepare_training_data_kestrel.sh tactis          # subset
#   sbatch --export=ALL,FILTERED_DATA=0 prepare_training_data_kestrel.sh   # unfiltered data
#
# Logs: this job's prepare_training_data_<jobid>.out, plus one log per variant:
#   <wind-forecasting>/config/training/kestrel_fixes/data_<model>_<jobid>.log

set -euo pipefail

WF_ROOT=${WF_ROOT:-$HOME/toolboxes/wind_forecasting_env/wind-forecasting}
export FILTERED_DATA=${FILTERED_DATA:-1}

echo "Job ${SLURM_JOB_ID:-local} on $(hostname), $(nproc) cores, $(free -g | awk '/Mem:/{print $2}') GB"
PREPARE_DATA=1 PREPARE_INLINE=1 WF_ROOT=${WF_ROOT} \
    bash "${WF_ROOT}/wind_forecasting/run_scripts/train_scripts/train_latest_configs_kestrel.sh" "$@"
echo "Finished; sacct -j ${SLURM_JOB_ID:-?} -o JobID,Elapsed,MaxRSS for time and peak memory"
