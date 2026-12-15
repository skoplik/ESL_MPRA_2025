#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=combine_data.sh.%J.err
#SBATCH --output=combine_data.sh.%J.out
#SBATCH -p yu
#SBATCH --gres=gpu:1


script="$SLURM_SUBMIT_DIR/../Figure_3/model_retraining/P000--Exon_Skipping_Library/src/filter_data.py"
bash_scripts="."
cd $SLURM_SUBMIT_DIR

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
config_file="$bash_scripts/combine_data_config.sh"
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

ensure_csv $main_dataframe
ensure_csv $alt_isoforms_dataframe
ensure_csv $supertable_file

set -e
python3 $script \
--raw_data_directory=$raw_data_directory \
--main_dataframe=$main_dataframe \
--alt_isoforms_dataframe=$alt_isoforms_dataframe \
--supertable_file=$supertable_file \
--output_path=$output_path \
--low_coverage_filter
