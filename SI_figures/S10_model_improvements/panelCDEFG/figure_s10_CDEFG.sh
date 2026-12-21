#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=figure_s10_CDEFG.sh.%J.err
#SBATCH --output=figure_s10_CDEFG.sh.%J.out
#SBATCH -p yu
#SBATCH --gres=gpu:1


script="$SLURM_SUBMIT_DIR/../../SI_figures/S10_model_improvements/s10_figures.py"
bash_scripts="."


### Define config file and conda environment
config_file="$bash_scripts/figure_s10_CDEFG_config.sh"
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

set -e
python3 $script \
--output_dir=$output_dir \
--all_predictions_path=$all_predictions_path \
--merged_df_path=$merged_df_path \
--clinvar_annotations=$clinvar_annotations \
--mse_improvements_dir=$mse_improvements_dir \
--nssm_exons=$nssm_exons \
--min_family_size=$min_family_size \
--nssm_vmin=$nssm_vmin \
--nssm_vmax=$nssm_vmax
