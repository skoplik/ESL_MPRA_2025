#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=bash_outputs/make_filters.sh.%J.err
#SBATCH --output=bash_outputs/make_filters.sh.%J.out
#SBATCH -p yu
#SBATCH --gres=gpu:1


script="/storage/yu/Projects/P000--ESL_continuation/GitHub/P000--Exon_Skipping_Library/make_filters.py"
bash_scripts="/storage/yu/Projects/P000--ESL_continuation/GitHub/P000--Exon_Skipping_Library/bash_scripts"


### Define config file and conda environment

config_file="$bash_scripts/config/make_filters/make_filters.sh"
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
--merged_df_path=$merged_df_path \
--all_samples_path=$all_samples_path \
--mmsplice_predictions_path=$mmsplice_predictions_path \
--mtsplice_predictions_path=$mtsplice_predictions_path \
--output_dir=$output_dir

# copy bash .err and .out files to plot destination
bash_out_copy=$output_dir/bash_outputs
mkdir -p $bash_out_copy
cp $bash_scripts/bash_outputs/make_filters.sh.${SLURM_JOB_ID}.out $bash_out_copy
cp $bash_scripts/bash_outputs/make_filters.sh.${SLURM_JOB_ID}.err $bash_out_copy

