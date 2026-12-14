#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=mmsplice_predict.sh.%J.err
#SBATCH --output=mmsplice_predict.sh.%J.out
#SBATCH -p yu
#SBATCH --gres=gpu:1


script="$SLURM_SUBMIT_DIR/../../Figure_3/model_comparison/mmsplice_predict.py"
bash_scripts="."


### Define config file and conda environment
config_file="$bash_scripts/mmsplice_predict_config.sh"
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
--mmsplice_rt_weights_path=$mmsplice_rt_weights_path \
--mmsplice_baseline_dir=$mmsplice_baseline_dir \
--data_dir=$data_dir \
--output_dir=$output_dir
