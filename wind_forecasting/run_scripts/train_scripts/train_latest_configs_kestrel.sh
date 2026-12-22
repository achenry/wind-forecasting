#!/bin/bash
#SBATCH --account=mppoc
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --mem=80G
#SBATCH --output=%x-%j.out
#
# Retrain Informer, Autoformer, Spacetimeformer and TACTiS on Kestrel with the fixes on branch
# fix/critical-forecasting-bugs, each using the configuration of its most recent training run:
#
#   informer        training_inputs_storm_awaken_smoothed_pred60_external.yaml   (train_storm_smoothed_awaken_p60_external_h100_resume.sh)
#   autoformer      training_inputs_storm_awaken_smoothed_pred60_external.yaml   (train_autoformer_h100_1gpu.sh)
#   spacetimeformer training_inputs_storm_awaken_smoothed_pred60_external.yaml   (Storm job stf_train 15534293, 2026-02-16, 1 GPU)
#   tactis          training_inputs_storm_awaken_unsmoothed_pred60_tactis_phase0i_g.yaml (train_phase0i_g.sh)
#
# The Storm configs are copied to <WF_ROOT>/config/training/kestrel_fixes/ with the Storm paths
# replaced by the Kestrel ones (logging dirs, data paths, wandb user). Everything else (model,
# trainer and dataset settings) is kept.
# Hyperparameters: instead of --use_tuned_parameters (which needs the Storm Optuna DB), each model
# starts FRESH training with the hyperparameters stored in its reference checkpoint
# (run_model.py --extract_hparams_from_checkpoint for the model config, plus --override for the
# optimizer/scheduler hparams), extracted by extract_ckpt_hparams.py:
#   autoformer      autoformer_epoch=179-step=176438-val_loss=-0.40.ckpt
#   informer        informer_epoch169_val-0.83.ckpt
#   spacetimeformer spacetimeformer_epoch99_val-0.69.ckpt
#   tactis          quantilehead_manual_save_epoch99.ckpt
# found under <log_dir>/wind_forecasting_awaken_pred60_<model>/, where log_dir is experiment.log_dir
# of the Kestrel training config (training_inputs_kestrel_awaken_pred_smoothed.yaml).
# experiment.project_name gets a "_fixes" suffix so new checkpoints never mix with the old
# (leaky) ones.
# Use the generated configs for validation / case studies too.
#
# Usage (from a Kestrel login node, wind_forecasting_env NOT required):
#   bash train_latest_configs_kestrel.sh                  # submit all four models
#   bash train_latest_configs_kestrel.sh informer tactis  # submit a subset
#   DRY_RUN=1 bash train_latest_configs_kestrel.sh        # generate configs, print sbatch commands only
#   bash train_latest_configs_kestrel.sh --filtered       # train on the low-pass filtered UNSMOOTHED data (below)
#   bash train_latest_configs_kestrel.sh --filtered tactis
#
# --filtered (or FILTERED_DATA=1): every model trains on the unsmoothed AWAKEN data with ws_horz/ws_vert
# low-pass filtered by the controllers' first-order filter (time constant FILTER_TIME_CONST, default
# 30 s), created by wind_forecasting/preprocessing/filter_wind_components.py next to the Kestrel
# unsmoothed parquet (awaken_processed_unsmoothed_lpf30s_normalized.parquet). If that file does not
# exist yet, a CPU job creates it first and the training jobs wait for it (--dependency=afterok).
# The unsmoothed normalization constants are reused (the filter commutes with the normalization).
# Checkpoints go to <project>_fixes_lpf<T>s so they do not mix with the unfiltered runs.
#
# Environment variables:
#   WF_ROOT            wind-forecasting checkout   (default $HOME/toolboxes/wind_forecasting_env/wind-forecasting)
#   CKPT_LOG_DIR       where the reference checkpoint folders live
#                      (default: experiment.log_dir of training_inputs_kestrel_awaken_pred_smoothed.yaml)
#   EXTRACT_SCRIPT     path to extract_ckpt_hparams.py (default: next to this script)
#   FILTERED_DATA=1    same as --filtered
#   GPUS_ALL=<n>, GPUS_<MODEL>=<n>  GPUs per training job [4, DDP on one node]; GPUS_ALL=last for
#                      the last runs' counts (informer 4, others 1)
#   TEST_RUN=1         1-epoch, 20-batch smoke test on gpu-h100s, 30 min (separate *_test checkpoint folders)
#   TRAIN_PARTITION, TRAIN_TIME  [gpu-h100, 48:00:00]
#   PREPARE_DATA=1     instead of training: submit CPU jobs (standard partition, whole node, 24 h)
#                      that build the train-ready data and split files (run_model.py --mode dataset),
#                      one per distinct dataset variant; DATA_PARTITION, DATA_TIME change these
#   PREPARE_INLINE=1   with PREPARE_DATA=1: build the variants in parallel in the current (batch) job
#                      instead of submitting jobs (used by prepare_training_data_kestrel.sh)
#   REQUIRE_SPLITS=1   stop instead of submitting training if those files are missing (otherwise the
#                      GPU jobs spend hours building them; whoc's GPU pipeline sets this)
#   AFTER_JOB=<jid>    make the submitted jobs wait for this job (afterok) instead of submitting a
#                      filter job, e.g. the CPU pipeline's own filter job
#   NO_FILTER_JOB=1    with --filtered: stop if the filtered parquet is missing instead of submitting
#                      the (CPU) filtering job, e.g. when submitting from the GPU machine
#   FILTER_TIME_CONST  filter time constant in seconds for --filtered (default 30)
#   JOBIDS_FILE        if set, append "<model> <training job id> <generated config>" per submitted
#                      job to this file (used by whoc's run_pipeline_ml_gpu_kestrel.sh to chain
#                      validation jobs after training)
set -euo pipefail

WF_ROOT=${WF_ROOT:-$HOME/toolboxes/wind_forecasting_env/wind-forecasting}
CFG_DIR=${WF_ROOT}/config/training
OUT_CFG_DIR=${CFG_DIR}/kestrel_fixes
FIX_BRANCH=fix/critical-forecasting-bugs
SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
EXTRACT_SCRIPT=${EXTRACT_SCRIPT:-$(dirname "${SCRIPT_PATH}")/extract_ckpt_hparams.py}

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

# --------------------------------------------------------------------------------- job ----------
if [ -n "${SLURM_JOB_ID:-}" ] && [ -n "${MODEL:-}" ]; then
    set +u; activate_env; set -u
    export NUMEXPR_MAX_THREADS=128
    export WANDB_DIR=${WANDB_DIR:-/projects/awaken/ahenry/wind_forecasting/logging/}

    API_FILE="${WF_ROOT}/wind_forecasting/run_scripts/.wandb_api_key"
    if [ -f "${API_FILE}" ]; then source "${API_FILE}"; else echo "WARNING: no WandB key at ${API_FILE}" >&2; fi
    ulimit -n 65535

    echo "MODEL=${MODEL} CONFIG=${CONFIG} GPUS=${SLURM_GPUS_ON_NODE:-?} NTASKS=${SLURM_NTASKS:-?}"
    echo "wind-forecasting commit: $(git -C "${WF_ROOT}" rev-parse --short HEAD) ($(git -C "${WF_ROOT}" branch --show-current))"
    if [ "${RUN_MODE:-train}" = "dataset" ]; then
        # CPU job: build the train-ready data and train/val/test split files for this config/model
        # (run_model.py --mode dataset); training jobs then load them instead of building them
        cd "${WF_ROOT}/wind_forecasting/run_scripts"
        python run_model.py --config "${CONFIG}" --model "${MODEL}" --mode dataset
        exit $?
    fi
    echo "run_model args: ${RUN_ARGS}"
    echo "allocated: $(scontrol show job "${SLURM_JOB_ID}" 2>/dev/null | grep -oE 'AllocTRES=[^ ]+')"
    # GPUs each task sees (all tasks should list all allocated GPUs for one DDP run)
    srun bash -c 'echo "task ${SLURM_PROCID} on $(hostname): CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"' || true

    cd "${WF_ROOT}/wind_forecasting/run_scripts"
    # shellcheck disable=SC2086
    srun python run_model.py --config "${CONFIG}" --model "${MODEL}" --mode train ${RUN_ARGS}
    exit $?
fi

# --------------------------------------------------------------------------- submitter ----------
missing_data_files() {  # missing_data_files <config> <model>: print the train-ready/split files training would build
    PYTHONPATH="${WF_ROOT}:${PYTHONPATH:-}" python - "$1" "$2" <<'EOF'
import os, sys, logging, yaml, polars as pl
logging.disable(logging.CRITICAL)
from wind_forecasting.preprocessing.data_module import DataModule
cfg, model = sys.argv[1:]
d = yaml.safe_load(open(cfg))["dataset"]
# same DataModule settings as run_model.py (train and dataset modes)
dm = DataModule(normalized_data_path=d["data_path"], n_splits=d["n_splits"], continuity_groups=None,
                train_split=1.0 - d["val_split"] - d["test_split"], val_split=d["val_split"],
                test_split=d["test_split"], prediction_length=d["prediction_length"],
                context_length=d["context_length"], target_prefixes=["ws_horz", "ws_vert"],
                feat_dynamic_real_prefixes=["nd_cos", "nd_sin"], freq=d["resample_freq"],
                target_suffixes=d["target_turbine_ids"], per_turbine_target=d["per_turbine_target"],
                as_lazyframe=True, dtype=pl.Float32,
                use_normalization=False if model == "tactis" else d.get("normalize", True),
                normalization_consts_path=d["normalization_consts_path"])
paths = [dm.train_ready_data_path] + [dm.get_split_file_path(s) for s in ("train", "val", "test")]
print("\n".join(p for p in paths if not os.path.exists(p)))
EOF
}

FILTERED_DATA=${FILTERED_DATA:-0}
FILTER_TIME_CONST=${FILTER_TIME_CONST:-30}
MODELS=()
for arg in "$@"; do
    if [ "$arg" = "--filtered" ]; then FILTERED_DATA=1; else MODELS+=("$arg"); fi
done
[ ${#MODELS[@]} -eq 0 ] && MODELS=(informer autoformer spacetimeformer tactis)

# 1) make sure the fixes are checked out
branch=$(git -C "${WF_ROOT}" branch --show-current)
if [ "${branch}" != "${FIX_BRANCH}" ]; then
    echo "ERROR: ${WF_ROOT} is on '${branch}', expected '${FIX_BRANCH}' (git -C ${WF_ROOT} checkout ${FIX_BRANCH})" >&2
    exit 1
fi
if ! grep -q "_persist_future_feat_dynamic_real" "${WF_ROOT}/wind_forecasting/preprocessing/pytorch_dataset.py"; then
    echo "ERROR: future-yaw fix not found in pytorch_dataset.py; pull ${FIX_BRANCH}." >&2
    exit 1
fi

declare -A SRC REF GPUS CPUS ARGS
SRC[informer]=${CFG_DIR}/training_inputs_storm_awaken_smoothed_pred60_external.yaml
SRC[autoformer]=${CFG_DIR}/training_inputs_storm_awaken_smoothed_pred60_external.yaml
SRC[spacetimeformer]=${CFG_DIR}/training_inputs_storm_awaken_smoothed_pred60_external.yaml
SRC[tactis]=${CFG_DIR}/training_inputs_storm_awaken_unsmoothed_pred60_tactis_phase0i_g.yaml
REF[informer]=${CFG_DIR}/training_inputs_kestrel_awaken_pred_smoothed.yaml
REF[autoformer]=${CFG_DIR}/training_inputs_kestrel_awaken_pred_smoothed.yaml
REF[spacetimeformer]=${CFG_DIR}/training_inputs_kestrel_awaken_pred_smoothed.yaml
REF[tactis]=${CFG_DIR}/training_inputs_kestrel_awaken_pred_unsmoothed.yaml
GPUS[informer]=4;        CPUS[informer]=8
GPUS[autoformer]=1;      CPUS[autoformer]=8
GPUS[spacetimeformer]=1; CPUS[spacetimeformer]=16
GPUS[tactis]=1;          CPUS[tactis]=16
COMMON_TRAINER="trainer.limit_train_batches=null trainer.val_check_interval=1.0"
# same arguments as each model's most recent run, minus --checkpoint (never resume old weights)
# and --use_tuned_parameters (hyperparameters come from the reference checkpoints, step 3)
ARGS[informer]="--seed 42 --override trainer.max_epochs=200 ${COMMON_TRAINER}"
ARGS[autoformer]="--seed 42 --override trainer.max_epochs=200 ${COMMON_TRAINER} trainer.strategy=auto trainer.devices=1"
ARGS[spacetimeformer]="--seed 42 --override trainer.max_epochs=200 ${COMMON_TRAINER}"
ARGS[tactis]="--seed 42 --single_gpu --override trainer.max_epochs=200"

# GPUs per model: 4 by default (DDP on all 4 H100s of one node; the data module splits the data
# across ranks), replacing the single-GPU settings of autoformer/spacetimeformer/tactis's last runs.
# GPUS_ALL=<n> or GPUS_<MODEL>=<n> (e.g. GPUS_TACTIS=1) override; GPUS_ALL=last restores the GPU
# counts of the last runs (informer 4, others 1).
for m in informer autoformer spacetimeformer tactis; do
    v=GPUS_${m^^}
    n=${!v:-${GPUS_ALL:-4}}
    [ "${n}" = "last" ] && continue
    GPUS[$m]=${n}
    if [ "${n}" -gt 1 ]; then
        a=" ${ARGS[$m]} "
        a=${a// --single_gpu / }
        a=${a// trainer.strategy=auto trainer.devices=1 / }
        a=${a/ --override / --override trainer.strategy=ddp trainer.devices=${n} }
        a=${a# }; ARGS[$m]=${a% }
    fi
done

# TEST_RUN=1: short multi-GPU smoke test (1 epoch of 20 train / 5 val batches) on gpu-h100s, into
# separate *_test project folders so the real runs' "latest" checkpoints are not affected.
TRAIN_PARTITION=${TRAIN_PARTITION:-gpu-h100}   # <= 2 days
TRAIN_TIME=${TRAIN_TIME:-48:00:00}
if [ "${TEST_RUN:-0}" = "1" ]; then
    TRAIN_PARTITION=gpu-h100s; TRAIN_TIME=00:30:00
    for m in "${MODELS[@]}"; do
        a=${ARGS[$m]//trainer.max_epochs=200/trainer.max_epochs=1}
        a=${a//trainer.limit_train_batches=null/}
        ARGS[$m]="${a/--override /--override trainer.limit_train_batches=20 trainer.limit_val_batches=5 }"
    done
fi

# 2) generate Kestrel copies of the configs
set +u; activate_env; set -u
mkdir -p "${OUT_CFG_DIR}"
declare -A OUT

# optional: low-pass filtered unsmoothed data
DATA_PATH_OVERRIDE=""; CONSTS_OVERRIDE=""; PROJECT_SUFFIX="_fixes"; FILTER_JOB_ID=""
if [ "${FILTERED_DATA}" = "1" ]; then
    UNSMOOTHED_REF=${CFG_DIR}/training_inputs_kestrel_awaken_pred_unsmoothed.yaml
    read -r UNSMOOTHED_DATA CONSTS_OVERRIDE < <(python -c "import yaml,sys; d=yaml.safe_load(open(sys.argv[1]))['dataset']; print(d['data_path'], d['normalization_consts_path'])" "${UNSMOOTHED_REF}")
    FILTER_SCRIPT=${WF_ROOT}/wind_forecasting/preprocessing/filter_wind_components.py
    DATA_PATH_OVERRIDE=$(python "${FILTER_SCRIPT}" --input "${UNSMOOTHED_DATA}" --time_const "${FILTER_TIME_CONST}" --print_output_path)
    PROJECT_SUFFIX="_fixes_lpf${FILTER_TIME_CONST}s"
    echo "Filtered data: ${DATA_PATH_OVERRIDE} (from ${UNSMOOTHED_DATA}, time constant ${FILTER_TIME_CONST} s)"
    if [ ! -f "${DATA_PATH_OVERRIDE}" ] && [ "${NO_FILTER_JOB:-0}" = "1" ]; then
        echo "ERROR: ${DATA_PATH_OVERRIDE} does not exist. Create it on the CPU machine first:" >&2
        echo "  sbatch ${WF_ROOT}/wind_forecasting/run_scripts/filter_wind_components_kestrel.sh ${FILTER_TIME_CONST}" >&2
        exit 1
    fi
    if [ ! -f "${DATA_PATH_OVERRIDE}" ] && [ -z "${AFTER_JOB:-}" ]; then
        filter_cmd=(sbatch --parsable --job-name=filter_wind_lpf${FILTER_TIME_CONST}s
                    --output="${OUT_CFG_DIR}/filter_wind_%j.out"
                    --export="ALL,WF_ROOT=${WF_ROOT},INPUT=${UNSMOOTHED_DATA},OUTPUT=${DATA_PATH_OVERRIDE}"
                    "${WF_ROOT}/wind_forecasting/run_scripts/filter_wind_components_kestrel.sh" "${FILTER_TIME_CONST}")
        if [ "${DRY_RUN:-0}" = "1" ]; then
            printf 'DRY_RUN:'; printf ' %q' "${filter_cmd[@]}"; echo
            FILTER_JOB_ID=DRYRUN
        else
            FILTER_JOB_ID=$("${filter_cmd[@]}")
            echo "Submitted filtering job ${FILTER_JOB_ID}; training jobs will wait for it."
        fi
    fi
fi
if [ "${TEST_RUN:-0}" = "1" ]; then PROJECT_SUFFIX="${PROJECT_SUFFIX}_test"; fi
for m in "${MODELS[@]}"; do
    [ -n "${SRC[$m]:-}" ] || { echo "ERROR: unknown model '$m'" >&2; exit 1; }
    OUT[$m]=${OUT_CFG_DIR}/$(basename "${SRC[$m]}" .yaml)_kestrel${PROJECT_SUFFIX}.yaml
    python - "${SRC[$m]}" "${REF[$m]}" "${OUT[$m]}" "${WF_ROOT}" "${PROJECT_SUFFIX}" "${DATA_PATH_OVERRIDE}" "${CONSTS_OVERRIDE}" <<'EOF'
import sys, yaml
src_path, ref_path, out_path, wf_root, project_suffix, data_path, consts_path = sys.argv[1:]
src = yaml.safe_load(open(src_path))
ref = yaml.safe_load(open(ref_path))

# Storm -> Kestrel: paths and accounts only
if True:
    for k in ("log_dir", "username"):
        src["experiment"][k] = ref["experiment"][k]
    src["experiment"]["project_root"] = wf_root
    for k in ("entity", "wandb_dir", "optuna_dir", "checkpoint_dir", "slurm_output_dir"):
        src["logging"][k] = ref["logging"][k]
    for k in ("data_path", "normalization_consts_path"):
        src["dataset"][k] = ref["dataset"][k]

# new checkpoint/log directory; run_name kept so tuned studies are still found
src["experiment"]["project_name"] = src["experiment"]["project_name"] + project_suffix
if data_path:  # --filtered
    src["dataset"]["data_path"] = data_path
    src["dataset"]["normalization_consts_path"] = consts_path

left = [line for line in yaml.safe_dump(src).splitlines() if "/dss/" in line or "taed7566" in line]
if left:
    print("WARNING: Storm paths left in generated config:\n  " + "\n  ".join(left), file=sys.stderr)
with open(out_path, "w") as fp:
    fp.write(f"# Generated from {src_path} for Kestrel by train_latest_configs_kestrel.sh\n")
    yaml.safe_dump(src, fp, sort_keys=False)
print(f"  wrote {out_path}")
EOF
done

# 2b) data preparation on CPU (PREPARE_DATA=1): one run_model.py --mode dataset job per distinct
#     dataset variant (informer/autoformer/spacetimeformer share one, TACTiS is denormalized), and
#     no training. Variants whose files all exist are skipped.
DEP_JOB=${AFTER_JOB:-${FILTER_JOB_ID}}
if [ "${PREPARE_DATA:-0}" = "1" ]; then
    declare -A SEEN
    INLINE_PIDS=(); INLINE_NAMES=()
    for m in "${MODELS[@]}"; do
        missing=$(missing_data_files "${OUT[$m]}" "$m")
        if [ -z "${missing}" ]; then echo "  data for ${m}: all files exist, skipping"; continue; fi
        key=$(echo "${missing}" | head -1)   # the train-ready file identifies the variant
        if [ -n "${SEEN[$key]:-}" ]; then echo "  data for ${m}: same variant as ${SEEN[$key]}"; continue; fi
        SEEN[$key]=$m
        if [ "${PREPARE_INLINE:-0}" = "1" ]; then
            # inside a batch job (prepare_training_data_kestrel.sh): build all variants in parallel here
            log="${OUT_CFG_DIR}/data_${m}_${SLURM_JOB_ID:-local}.log"
            echo "  data for ${m}: building in this job (log ${log})"
            if [ "${DRY_RUN:-0}" = "1" ]; then continue; fi
            (cd "${WF_ROOT}/wind_forecasting/run_scripts" && \
             python run_model.py --config "${OUT[$m]}" --model "${m}" --mode dataset) > "${log}" 2>&1 &
            INLINE_PIDS+=("$!"); INLINE_NAMES+=("${m}")
            continue
        fi
        cmd=(sbatch --job-name="data_${m}${PROJECT_SUFFIX}" --partition="${DATA_PARTITION:-standard}"
             --time="${DATA_TIME:-24:00:00}" --nodes=1 --ntasks=1 --exclusive --mem=0
             --output="${OUT_CFG_DIR}/data_${m}_%j.out")
        if [ -n "${DEP_JOB}" ]; then cmd+=(--dependency="afterok:${DEP_JOB}"); fi
        cmd+=(--export="ALL,MODEL=${m},CONFIG=${OUT[$m]},RUN_MODE=dataset,WF_ROOT=${WF_ROOT}" "${SCRIPT_PATH}")
        if [ "${DRY_RUN:-0}" = "1" ]; then
            printf 'DRY_RUN:'; printf ' %q' "${cmd[@]}"; echo
            jid="DRYRUN_data_${m}"
        else
            jid=$("${cmd[0]}" --parsable "${cmd[@]:1}")
            echo "Submitted data preparation for ${m}: job ${jid}, log ${OUT_CFG_DIR}/data_${m}_${jid}.out"
        fi
        if [ -n "${JOBIDS_FILE:-}" ]; then echo "data_${m} ${jid} ${OUT[$m]}" >> "${JOBIDS_FILE}"; fi
    done
    status=0
    for i in "${!INLINE_PIDS[@]}"; do
        if wait "${INLINE_PIDS[$i]}"; then
            echo "  data for ${INLINE_NAMES[$i]}: done"
        else
            echo "ERROR: building data for ${INLINE_NAMES[$i]} failed (see its log)" >&2; status=1
        fi
    done
    for m in "${MODELS[@]}"; do
        left=$(missing_data_files "${OUT[$m]}" "$m")
        if [ -n "${left}" ] && [ "${DRY_RUN:-0}" != "1" ] && [ ${#INLINE_PIDS[@]} -gt 0 ]; then
            echo "ERROR: still missing for ${m}: ${left//$'\n'/ }" >&2; status=1
        fi
    done
    exit ${status}
fi
if [ "${REQUIRE_SPLITS:-0}" = "1" ]; then
    all_missing=""
    for m in "${MODELS[@]}"; do
        missing=$(missing_data_files "${OUT[$m]}" "$m")
        if [ -n "${missing}" ]; then all_missing+="  ${m}: ${missing//$'\n'/ }"$'\n'; fi
    done
    if [ -n "${all_missing}" ]; then
        echo "ERROR: training data/split files missing (training would build them on the GPU nodes):" >&2
        printf '%s' "${all_missing}" >&2
        echo "Build them on the CPU machine first (run_pipeline_baselines_cpu_kestrel.sh does this), or:" >&2
        echo "  sbatch --export=ALL,FILTERED_DATA=${FILTERED_DATA} ${WF_ROOT}/wind_forecasting/run_scripts/prepare_training_data_kestrel.sh" >&2
        if [ "${DRY_RUN:-0}" != "1" ]; then exit 1; fi
    fi
fi

# 3) hyperparameters from the reference checkpoints: model config via
#    --extract_hparams_from_checkpoint, optimizer/scheduler hparams via --override
[ -f "${EXTRACT_SCRIPT}" ] || { echo "ERROR: ${EXTRACT_SCRIPT} not found" >&2; exit 1; }
CKPT_LOG_DIR=${CKPT_LOG_DIR:-$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['experiment']['log_dir'])" "${CFG_DIR}/training_inputs_kestrel_awaken_pred_smoothed.yaml")}
echo "Reference checkpoints: ${CKPT_LOG_DIR}/wind_forecasting_awaken_pred60_<model>/"
for m in "${MODELS[@]}"; do
    ckpt=$(python "${EXTRACT_SCRIPT}" --log_dir "${CKPT_LOG_DIR}" --models "$m" --print path)
    hp=$(python "${EXTRACT_SCRIPT}" --log_dir "${CKPT_LOG_DIR}" --models "$m" --print overrides)
    python "${EXTRACT_SCRIPT}" --log_dir "${CKPT_LOG_DIR}" --models "$m" --print summary \
        > "${OUT_CFG_DIR}/${m}_ckpt_hparams_summary.txt"
    echo "  $m: hyperparameters from ${ckpt} (summary in ${OUT_CFG_DIR}/${m}_ckpt_hparams_summary.txt)"
    if [[ "${hp}" == *,* ]]; then
        echo "ERROR: override values for $m contain commas, which sbatch --export cannot pass: ${hp}" >&2
        exit 1
    fi
    ARGS[$m]="--extract_hparams_from_checkpoint ${ckpt} ${ARGS[$m]} ${hp}"
done

# 4) submit one job per model
for m in "${MODELS[@]}"; do
    cmd=(sbatch --job-name="train_${m}${PROJECT_SUFFIX}" --partition="${TRAIN_PARTITION}" --time="${TRAIN_TIME}"
         --nodes=1 --gres="gpu:${GPUS[$m]}" --ntasks-per-node="${GPUS[$m]}" --cpus-per-task="${CPUS[$m]}")
    # all 4 GPUs -> the whole node (each model on its own node)
    if [ "${GPUS[$m]}" -ge 4 ]; then cmd+=(--exclusive --mem=0); fi
    if [ -n "${DEP_JOB}" ]; then cmd+=(--dependency="afterok:${DEP_JOB}"); fi
    if [ -n "${PIPELINE_LOG_DIR:-}" ]; then cmd+=(--output="${PIPELINE_LOG_DIR}/train_${m}${PROJECT_SUFFIX}_%j.out"); fi
    cmd+=(
         --export="ALL,MODEL=${m},CONFIG=${OUT[$m]},RUN_ARGS=${ARGS[$m]},WF_ROOT=${WF_ROOT}"
         "${SCRIPT_PATH}")
    if [ "${DRY_RUN:-0}" = "1" ]; then
        printf 'DRY_RUN:'; printf ' %q' "${cmd[@]}"; echo
        jid="DRYRUN_${m}"
    else
        jid=$("${cmd[0]}" --parsable "${cmd[@]:1}")
        echo "Submitted ${m}: job ${jid}, log ${PIPELINE_LOG_DIR:-<submission dir>}/train_${m}${PROJECT_SUFFIX}_${jid}.out"
    fi
    if [ -n "${JOBIDS_FILE:-}" ]; then echo "${m} ${jid} ${OUT[$m]}" >> "${JOBIDS_FILE}"; fi
done
