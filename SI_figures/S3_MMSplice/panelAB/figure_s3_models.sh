#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=figure_s3_models.sh.%J.err
#SBATCH --output=figure_s3_models.sh.%J.out
#SBATCH -p yu
#SBATCH --gres=gpu:1


script="$SLURM_SUBMIT_DIR/../../../Figure_3/model_comparison/plot_all_models_comparison_MAY.py"
bash_scripts="."
cd $SLURM_SUBMIT_DIR


### Define config file and conda environment
config_file="$bash_scripts/figure_s3_models_config.sh"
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

ensure_tar_gz "../../../Figure_3/filters"

set -e
python3 $script \
--MEGA_FILE="$MEGA_FILE" \
--PLOTDIR="$PLOTDIR" \
--FILTERS="$FILTERS" \
--FILTER_LABELS="$FILTER_LABELS" \
--MODEL_KEYS="$MODEL_KEYS" \
--TRUE_COL="$TRUE_COL" \
--R_SIZE="$R_SIZE" \
--XLABEL_SIZE="$XLABEL_SIZE" \
--YLABEL_SIZE="$YLABEL_SIZE" \
--TITLE_SIZE="$TITLE_SIZE" \
--TICK_SIZE="$TICK_SIZE" \
--SET_PLOT_PARAMS="$SET_PLOT_PARAMS" \
--LABEL_ARRANGE_MODE="$LABEL_ARRANGE_MODE" \
--PLOT_RHO="$PLOT_RHO"
