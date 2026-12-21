#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=build_mega.sh.%J.err
#SBATCH --output=build_mega.sh.%J.out
#SBATCH -p yu
#SBATCH --gres=gpu:1


script="$SLURM_SUBMIT_DIR/../../Figure_3/model_comparison/build_mega_GCF.py"
bash_scripts="."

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

### Define config file and conda environment
config_file="$bash_scripts/build_mega_config.sh"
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

# decompress prediction directories
# if not generated
ensure_tar_gz "$(dirname $alphagenome_16kb_path)"
ensure_tar_gz "$(dirname $alphagenome_1Mb_path)"
ensure_tar_gz "$(dirname $spliceai_path)"
ensure_tar_gz "$(dirname $mmsplice_path)"
ensure_tar_gz "$(dirname $pangolin_data_path)"
ensure_tar_gz "$(dirname $hal_data_path)"

set -e
python3 $script \
--alphagenome_16kb_path="$alphagenome_16kb_path" \
--alphagenome_1Mb_path="$alphagenome_1Mb_path" \
--spliceai_path="$spliceai_path" \
--mmsplice_path="$mmsplice_path" \
--pangolin_data_path="$pangolin_data_path" \
--hal_data_path="$hal_data_path" \
--output_path="$output_path" \
