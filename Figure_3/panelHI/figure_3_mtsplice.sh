#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=figure_3_mtsplice.sh.%J.err
#SBATCH --output=figure_3_mtsplice.sh.%J.out
#SBATCH -p yu
#SBATCH --gres=gpu:1


script="$SLURM_SUBMIT_DIR/../../Figure_3/cell_type_specific/make_mtsplice_plots.py"
bash_scripts="."


### Define config file and conda environment
config_file="$bash_scripts/figure_3_mtsplice_config.sh"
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
ensure_tar_gz "$predictions_dir"

set -e
python3 $script \
--predictions_dir=$predictions_dir \
--output_dir=$output_dir \
--split=$split \
--fontsize=$fontsize \
--baseline_fig_height=$baseline_fig_height \
--retrained_fig_height=$retrained_fig_height \
--var_id_filter_path=$var_id_filer_path
