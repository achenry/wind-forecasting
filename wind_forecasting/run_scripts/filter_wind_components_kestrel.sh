#!/bin/bash
#SBATCH --job-name=filter_wind
#SBATCH --account=mppoc
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out

# Low-pass filter ws_horz_*/ws_vert_* of the unsmoothed AWAKEN parquet on a Kestrel standard node
# (the whole node's memory, --mem=0; if it runs out, use --partition=bigmem) with wind_forecasting/preprocessing/filter_wind_components.py.
#
# The input is dataset.data_path of the Kestrel unsmoothed training config, and the output goes
# next to it, e.g.
#   /scratch/ahenry/kfs3-flash/awaken_processed_unsmoothed_normalized.parquet
#   -> /scratch/ahenry/kfs3-flash/awaken_processed_unsmoothed_lpf30s_normalized.parquet
# which is the path train_latest_configs_kestrel.sh --filtered and the whoc pipelines write into the
# generated configs (and the existing unsmoothed normalization consts csv stays valid).
#
# Usage:
#   sbatch filter_wind_components_kestrel.sh                 # time constant 30 s
#   sbatch filter_wind_components_kestrel.sh 60              # other time constant
#   sbatch --export=ALL,OVERWRITE=1 filter_wind_components_kestrel.sh   # regenerate an existing file
# Environment variables: WF_ROOT, REF_CONFIG (config whose dataset.data_path is the input),
#   INPUT / OUTPUT (override the paths), OVERWRITE=1

set -euo pipefail

FILTER_TIME_CONST=${1:-${FILTER_TIME_CONST:-30}}
WF_ROOT=${WF_ROOT:-$HOME/toolboxes/wind_forecasting_env/wind-forecasting}
REF_CONFIG=${REF_CONFIG:-${WF_ROOT}/config/training/training_inputs_kestrel_awaken_pred_unsmoothed.yaml}
FILTER_SCRIPT=${WF_ROOT}/wind_forecasting/preprocessing/filter_wind_components.py

activate_env() {
    # Tolerate errors from module/conda scripts (e.g. "module purge" unloading an anaconda3 module
    # inherited from the submitting shell runs "conda deactivate", which fails in a batch shell),
    # then check that the env really is active.
    set +eu
    module purge
    ml anaconda3
    eval "$(mamba shell hook --shell bash)"
    mamba activate wind_forecasting_env
    set -eu
    if [ "$(basename "${CONDA_PREFIX:-none}")" != "wind_forecasting_env" ]; then
        echo "ERROR: could not activate wind_forecasting_env (CONDA_PREFIX=${CONDA_PREFIX:-unset})" >&2
        exit 1
    fi
    echo "Activated ${CONDA_PREFIX} ($(python --version 2>&1))"
}
activate_env

INPUT=${INPUT:-$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['dataset']['data_path'])" "${REF_CONFIG}")}
OUTPUT=${OUTPUT:-$(python "${FILTER_SCRIPT}" --input "${INPUT}" --time_const "${FILTER_TIME_CONST}" --print_output_path)}
EXTRA=()
if [ "${OVERWRITE:-0}" = "1" ]; then EXTRA+=(--overwrite); fi

echo "Node $(hostname), memory $(free -g | awk '/Mem:/{print $2}') GB"
echo "Input : ${INPUT}"
echo "Output: ${OUTPUT}"
python "${FILTER_SCRIPT}" --input "${INPUT}" --output "${OUTPUT}" \
    --time_const "${FILTER_TIME_CONST}" ${EXTRA[@]+"${EXTRA[@]}"}
ls -lh "${OUTPUT}"
# peak memory: sacct -j $SLURM_JOB_ID -o JobID,MaxRSS,Elapsed
