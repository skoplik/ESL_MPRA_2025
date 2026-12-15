#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=make_mtsplice_data_splits.sh.%J.err
#SBATCH --output=make_mtsplice_data_splits.sh.%J.out
#SBATCH -p yu
#SBATCH --gres=gpu:1


script="$SLURM_SUBMIT_DIR/../../Figure_3/model_retraining/P000--Exon_Skipping_Library/mtsplice_retraining/data_pipeline/get_tsplice_data.py"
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
config_file="$bash_scripts/make_mtsplice_data_splits_config.sh"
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

ensure_csv $merged_data_path
ensure_csv $all_samples_path
mkdir -p $tsplice_output_dir
mkdir -p $mtsplice_output_dir

set -e
python3 $script \
--merged_data_path=$merged_data_path \
--all_samples_path=$all_samples_path \
--mmsplice_data_dir=$mmsplice_data_dir \
--tsplice_output_dir=$tsplice_output_dir \
--mtsplice_output_dir=$mtsplice_output_dir \
--slurm_job_id=${SLURM_JOB_ID}
