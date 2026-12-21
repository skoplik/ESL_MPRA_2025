#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=bash_outputs/quantify_retrained_mmsplice_exon_mse.sh.%J.err
#SBATCH --output=bash_outputs/quantify_retrained_mmsplice_exon_mse.sh.%J.out
#SBATCH -p yu
#SBATCH --gres=gpu:1


project_root="/storage/yu/Projects/P000--ESL_continuation/GitHub/P000--Exon_Skipping_Library"
cd $project_root
bash_scripts="$project_root/bash_scripts"
bash_outputs="$bash_scripts/bash_outputs"
config_dir="$bash_scripts/config/quantify_retrained_mmsplice"

config_file="$config_dir/quantify_mse_mae_all.sh"

source $config_file
echo config file: $(ls ${config_file})

module load anaconda3/2024.06
source ~/.bashrc
conda activate tf_2.17_cuda_12.3



set -e
python3 mtsplice_retraining/quantify_exons/quantify_retrained_mmsplice_exon_mse.py \
--mmsplice_dir=$mmsplice_dir \
--data_dir=$data_dir \
--thresholds=$thresholds \
--drop_double_vars=$drop_double_vars \
--split="Test" \
--err="MSE"


python3 mtsplice_retraining/quantify_exons/quantify_retrained_mmsplice_exon_mse.py \
--mmsplice_dir=$mmsplice_dir \
--data_dir=$data_dir \
--thresholds=$thresholds \
--drop_double_vars=$drop_double_vars \
--split="Val" \
--err="MSE"


python3 mtsplice_retraining/quantify_exons/quantify_retrained_mmsplice_exon_mse.py \
--mmsplice_dir=$mmsplice_dir \
--data_dir=$data_dir \
--thresholds=$thresholds \
--drop_double_vars=$drop_double_vars \
--split="Train" \
--err="MSE"


python3 mtsplice_retraining/quantify_exons/quantify_retrained_mmsplice_exon_mse.py \
--mmsplice_dir=$mmsplice_dir \
--data_dir=$data_dir \
--thresholds=$thresholds \
--drop_double_vars=$drop_double_vars \
--split="Test" \
--err="MAE"


python3 mtsplice_retraining/quantify_exons/quantify_retrained_mmsplice_exon_mse.py \
--mmsplice_dir=$mmsplice_dir \
--data_dir=$data_dir \
--thresholds=$thresholds \
--drop_double_vars=$drop_double_vars \
--split="Val" \
--err="MAE"


python3 mtsplice_retraining/quantify_exons/quantify_retrained_mmsplice_exon_mse.py \
--mmsplice_dir=$mmsplice_dir \
--data_dir=$data_dir \
--thresholds=$thresholds \
--drop_double_vars=$drop_double_vars \
--split="Train" \
--err="MAE"


output_dir="$mmsplice_dir/improved_mse_mae_exons/bash_outputs"
log_file="$bash_outputs/quantify_retrained_mmsplice_exon_mse.sh."
err_file="$log_file${SLURM_JOB_ID}.err"
out_file="$log_file${SLURM_JOB_ID}.out"
for dir in $output_dir; do cp $err_file $out_file "$dir"; done






