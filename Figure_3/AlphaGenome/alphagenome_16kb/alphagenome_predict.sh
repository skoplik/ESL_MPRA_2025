#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=alphagenome_predict.sh.%J.err
#SBATCH --output=alphagenome_predict.sh.%J.out
#SBATCH -p yu
#SBATCH --gres=gpu:1


script="$SLURM_SUBMIT_DIR/../../../Figure_3/model_retraining/P000--Exon_Skipping_Library/spliceai_and_ag_testing/run_alphagenome_predictions_local.py"
bash_scripts="."

parallel_split=$1

### Define config file and conda environment
config_file="$bash_scripts/alphagenome_predict_config_16kb.sh"
conda_env="alphagenome"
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
source "$config_file"

echo "Activating conda environment: $conda_env"
conda activate $conda_env

set -e
python3 "$script" \
--alphagenome_path="$alphagenome_path" \
--merged_df_path="$merged_df_path" \
--output_tsv="$output_tsv" \
--alphagenome_track="$alphagenome_track" \
--alphagenome_method="$alphagenome_method" \
--output_tsv="$output_tsv" \
--alphagenome_track="$alphagenome_track" \
--donor_offset="$donor_offset" \
--acceptor_offset="$acceptor_offset" \
--alphagenome_context="$alphagenome_context" \
--use_strand_info="$use_strand_info" \
--parallel_split="$parallel_split" \
--n_gpus="4"
