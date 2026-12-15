#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=make_mmsplice_data_splits.sh.%J.err
#SBATCH --output=make_mmsplice_data_splits.sh.%J.out
#SBATCH -p yu
#SBATCH --gres=gpu:1


script="$SLURM_SUBMIT_DIR/../../Figure_3/model_retraining/P000--Exon_Skipping_Library/mmsplice_retraining/retrain_mmsplice_04_08_26.py"
bash_scripts="."

ensure_csv() {
    local csv="$1"

    if [[ -f "$csv" ]]; then
        return 0
    fi

    if [[ -f "${csv}.gz" ]]; then
        gzip -dk "${csv}.gz"
        return $?
    fi

    echo "Error: neither '$csv' nor '${csv}.gz' exists" >&2
    return 1
}


### Define config file and conda environment
config_file="$bash_scripts/make_mmsplice_data_splits_config.sh"
conda_env="tf_2.17_cuda_12.3"
###

source ~/.bashrc

# Parse config if passed in
for arg in "$@"; do
    case $arg in
        --config=*)
            config_file="${arg#*=}"
            shift
            ;;
    esac
done

# Check that config file exists
if [[ -f "$config_file" ]]; then
    echo "Using config file: $config_file"
else
    echo "ERROR: Config file does not exist: $config_file" >&2
    pwd
    exit 1
fi
source $config_file

echo "Activating conda environment: $conda_env"
conda activate $conda_env

ensure_csv "$merged_data_path"
mkdir -p "$(dirname $data_splits_dir)"

set -e
python3 $script \
--merged_df_path=$merged_df_path \
--data_splits_dir=$data_splits_dir \
--make_data \
--slurm_job_id=$SLURM_JOB_ID \
--config_file=$config_file \
--drop_margin_psi=$drop_margin_psi \
--balance_mode=$balance_mode
