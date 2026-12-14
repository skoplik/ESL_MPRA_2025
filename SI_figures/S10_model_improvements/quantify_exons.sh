#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=quantify_exons.sh.%J.err
#SBATCH --output=quantify_exons.sh.%J.out
#SBATCH -p yu
#SBATCH --gres=gpu:1


script="$SLURM_SUBMIT_DIR/../../Figure_3/model_retraining/P000--Exon_Skipping_Library/mmsplice_retraining/quantify_retrained_mmsplice_exon_mse2.py"
bash_scripts="."
cd $SLURM_SUBMIT_DIR


### Define config file and conda environment
config_file="$bash_scripts/quantify_exons_config.sh"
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
--mmsplice_splits_dir=$mmsplice_splits_dir \
--mmsplice_predictions_path=$mmsplice_predictions_path \
--output_dir=$output_dir \
--thresholds=$thresholds \
--split="Test" \
--drop_double_vars=$drop_double_vars \
--err="MSE"
python3 $script \
--mmsplice_splits_dir=$mmsplice_splits_dir \
--mmsplice_predictions_path=$mmsplice_predictions_path \
--output_dir=$output_dir \
--thresholds=$thresholds \
--split="Val" \
--drop_double_vars=$drop_double_vars \
--err="MSE"
python3 $script \
--mmsplice_splits_dir=$mmsplice_splits_dir \
--mmsplice_predictions_path=$mmsplice_predictions_path \
--output_dir=$output_dir \
--thresholds=$thresholds \
--split="Test" \
--drop_double_vars=$drop_double_vars \
--err="MAE"
python3 $script \
--mmsplice_splits_dir=$mmsplice_splits_dir \
--mmsplice_predictions_path=$mmsplice_predictions_path \
--output_dir=$output_dir \
--thresholds=$thresholds \
--split="Val" \
--drop_double_vars=$drop_double_vars \
--err="MAE"
