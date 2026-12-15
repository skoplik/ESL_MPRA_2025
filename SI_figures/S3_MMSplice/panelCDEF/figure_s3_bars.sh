#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=figure_s3_bars.sh.%J.err
#SBATCH --output=figure_s3_bars.sh.%J.out
#SBATCH -p yu
#SBATCH --gres=gpu:1


script="$SLURM_SUBMIT_DIR/../../../SI_figures/S3_MMSplice/make_barplots.py"
bash_scripts="."
cd $SLURM_SUBMIT_DIR


### Define config file and conda environment
config_file="$bash_scripts/figure_s3_bars_config.sh"
conda_env="tf_2.17_cuda_12.3"
###

source ~/.bashrc


ensure_tar_gz() {
    local folder=$1
    local archive="${folder}.tar.gz"
    if [[ ! -e $folder ]]; then
        if [[ -e $archive ]]; then
            echo "archive exists"
            tar -xzvf "$archive" -C "$(dirname "$archive")"
            return 0
        fi
        echo "Missing directory $folder"
        return 1
    fi
}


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

ensure_tar_gz "$predictions_path"
ensure_csv "$merged_df_path"

set -e
python3 $script \
--output_dir=$output_dir \
--predictions_path=$predictions_path \
--merged_df_path=$merged_df_path \
--xtick_fontsize=$xtick_fontsize \
--ylabel_fontsize=$ylabel_fontsize \
--title_fontsize=$title_fontsize \
--delta_fontsize=$delta_fontsize \
--legend_fontsize=$legend_fontsize
