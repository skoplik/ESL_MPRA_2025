#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=bash_outputs/run_all_s11_panels.sh.%J.err
#SBATCH --output=bash_outputs/run_all_s11_panels.sh.%J.out
#SBATCH -p yu
#SBATCH --gres=gpu:1

ensure_tar_gz() {
    local folder=$1
    local archive="${folder}.tar.gz"
    if [[ ! -e $folder ]]; then
        if [[ -e $archive ]]; then
            echo "archive exists"
            tar -xzvf "$archive" -C "$(dirname "$archive")"
            return 0
        fi
        echo "Missing directory $folder" >&2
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

figure_s11="$SLURM_SUBMIT_DIR"
figure_3="$figure_s11/../../Figure_3"
manifest_path="$figure_s11/../../_paper_figure_bundles/MANIFEST_SI.txt"
manifest_script="$figure_s11/../../_paper_figure_bundles/write_to_manifest.py"

set -e
ensure_tar_gz "$figure_3/AlphaGenome/alphagenome_cell/all_ontology_predictions"
ensure_tar_gz "$figure_3/model_retraining/data_splits"
ensure_csv "$figure_3/model_comparison/model_predictions_GCF.csv"
ensure_csv "$figure_s11/../../Data_Pre-Processing/Post-process_STAR_PSIs/output/merged_05_23_2026.csv"
ensure_csv "$figure_s11/../../Data_Pre-Processing/Post-process_STAR_PSIs/output/05_23_20261_e-2_ALL_WTS_VARS_NO_DELTAS_with_SI.csv"

# Get MTSplice and TSplice predictions
if [[ ! -d "$figure_3/MTSplice/mtsplice_predictions" ]]; then
    if [[ -e "$figure_3/MTSplice/mtsplice_predictions.tar.gz" ]]; then
        tar -xzvf "$figure_3/MTSplice/mtsplice_predictions.tar.gz" -C "$figure_3/MTSplice"
    else
        cd "$figure_3/MTSplice"
        source "mtsplice_predict_config.sh"
        script="$figure_3/model_comparison/mtsplice_predict.py"
        python3 $script \
        --mmsplice_weights_path=$mmsplice_weights_path \
        --mmsplice_module=$mmsplice_module \
        --tsplice_weights_dir=$tsplice_weights_dir \
        --tsplice_weights_files=$tsplice_weights_files \
        --tsplice_data_dir=$tsplice_data_dir \
        --mtsplice_data_dir=$mtsplice_data_dir \
        --output_dir=$output_dir
    fi
else
    echo "Skipping getting MTSplice/TSplice predictions (already exists)"
fi

cd "$figure_s11/panelAC"
source "figure_s11_alphagenome_config.sh"
script="$figure_s11/evaluate_ag_cell.py"
python3 $script \
--output_dir=$output_dir \
--alphagenome_dir=$alphagenome_dir \
--alphagenome_file=$alphagenome_file \
--tsplice_rt_predictions_path=$tsplice_rt_predictions_path \
--mtsplice_rt_predictions_path=$mtsplice_rt_predictions_path \
--all_samples_path=$all_samples_path \
--ref_filter_path=$ref_filter_path \
--merged_df_path=$merged_df_path \
--mtsplice_data_dir=$mtsplice_data_dir \
--split=$split \
--fontsize=$fontsize \
--fig_height=$fig_height \
--fig_width=$fig_width
python3 "$manifest_script" \
--figure_number="S11" \
--figure_panel="A" \
--description="AlphaGenome cell type-aware variant effect predictions" \
--manifest_path="$manifest_path" \
--figure_paths="SI_figures/S11_cell_type_models/panelAC/alphagenome_variant_cell_dlogit.tif"
python3 "$manifest_script" \
--figure_number="S11" \
--figure_panel="C" \
--description="AlphaGenome cell type-specific effect predictions " \
--manifest_path="$manifest_path" \
--figure_paths="SI_figures/S11_cell_type_models/panelAC/alphagenome_cell_dlogit.tif"


cd "$figure_s11/panelBD"
source "figure_s11_tsplice_config.sh"
script="$figure_s11/make_tsplice_plots.py"
python3 "$script" \
--predictions_dir=$predictions_dir \
--output_dir=$output_dir \
--split=$split \
--id_filter_path=$ref_filter_path
python3 "$manifest_script" \
--figure_number="S11" \
--figure_panel="B" \
--description="Retrained TSplice cell type-specific effect predictions" \
--manifest_path="$manifest_path" \
--figure_paths="SI_figures/S11_cell_type_models/panelBD/tsplice_retrained_test.tif"
python3 "$manifest_script" \
--figure_number="S11" \
--figure_panel="D" \
--description="Baseline TSplice modified for cell type predictions" \
--manifest_path="$manifest_path" \
--figure_paths="SI_figures/S11_cell_type_models/panelBD/tsplice_baseline_test.tif"

