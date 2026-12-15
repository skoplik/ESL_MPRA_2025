#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=bash_outputs/run_all_s10_panels.sh.%J.err
#SBATCH --output=bash_outputs/run_all_s10_panels.sh.%J.out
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
        echo "Missing directory $folder"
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

ensure_tsv() {
    local tsv="$1"

    if [[ -f "$tsv" ]]; then
        return 0
    fi

    if [[ -f "${tsv}.gz" ]]; then
        gzip -dk "${tsv}.gz"
        return $?
    fi

    echo "Error: neither '$tsv' nor '${tsv}.gz' exists" >&2
    return 1
}

figure_s10="$SLURM_SUBMIT_DIR"
figure_3="$figure_s10/../../Figure_3"
manifest_path="$figure_s10/../../_paper_figure_bundles/MANIFEST_SI.txt"
manifest_script="$figure_s10/../../_paper_figure_bundles/write_to_manifest.py"

set -e
ensure_tar_gz "$figure_3/filters"
ensure_tar_gz "$figure_3/model_retraining/data_splits"
ensure_csv "$figure_3/model_comparison/model_predictions_GCF.csv"
ensure_csv "$figure_s10/../../Data_Pre-Processing/Post-process_STAR_PSIs/output/merged_05_23_2026.csv"
ensure_tsv "$figure_s10/../../Data_Pre-Processing/supertable_ClinVar_matched_in_supertable.tsv"

cd "$figure_s10"
source "$figure_s10/quantify_exons_config.sh"
script="$figure_3/model_retraining/P000--Exon_Skipping_Library/mmsplice_retraining/quantify_retrained_mmsplice_exon_mse2.py"
python3 $script \
--mmsplice_predictions_path=$mmsplice_predictions_path \
--mmsplice_splits_dir=$mmsplice_splits_dir \
--thresholds=$thresholds \
--output_dir=$output_dir \
--drop_double_vars=$drop_double_vars \
--split="Test" \
--err="MSE"
python3 $script \
--mmsplice_predictions_path=$mmsplice_predictions_path \
--mmsplice_splits_dir=$mmsplice_splits_dir \
--thresholds=$thresholds \
--output_dir=$output_dir \
--drop_double_vars=$drop_double_vars \
--split="Test" \
--err="MAE"
python3 $script \
--mmsplice_predictions_path=$mmsplice_predictions_path \
--mmsplice_splits_dir=$mmsplice_splits_dir \
--thresholds=$thresholds \
--output_dir=$output_dir \
--drop_double_vars=$drop_double_vars \
--split="Val" \
--err="MSE"
python3 $script \
--mmsplice_predictions_path=$mmsplice_predictions_path \
--mmsplice_splits_dir=$mmsplice_splits_dir \
--thresholds=$thresholds \
--output_dir=$output_dir \
--drop_double_vars=$drop_double_vars \
--split="Val" \
--err="MAE"

cd "$figure_s10/panelAB"
source "$figure_s10/panelAB/figure_s10_AB_config.sh"
script="$figure_3/model_comparison/plot_all_models_comparison_MAY.py"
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
python3 "$manifest_script" \
--figure_number="S10" \
--figure_panel="A" \
--description="Baseline MMSplice scatterplots on test set" \
--manifest_path="$manifest_path" \
--figure_paths="SI_figures/S10_model_improvements/panelAB/MMSplice/general_bench_baseline_mmsplice_mmsplice_test_set.pdf,SI_figures/S10_model_improvements/panelAB/MMSplice/general_bench_baseline_mmsplice_mmsplice_test_0_or_1_filter.pdf"
python3 "$manifest_script" \
--figure_number="S10" \
--figure_panel="B" \
--description="AlphaGenome variant effect prediction on test sets" \
--manifest_path="$manifest_path" \
--figure_paths="SI_figures/S10_model_improvements/panelAB/AlphaGenome/general_bench_alphagenome_16kb_mmsplice_test_set.pdf,SI_figures/S10_model_improvements/panelAB/AlphaGenome/general_bench_alphagenome_16kb_mmsplice_test_0_or_1_filter.pdf"

cd "$figure_s10/panelCDEFG"
source "$figure_s10/panelCDEFG/figure_s10_CDEFG_config.sh"
script="$figure_s10/s10_figures.py"
python3 "$script" \
--output_dir=$output_dir \
--all_predictions_path=$all_predictions_path \
--merged_df_path=$merged_df_path \
--clinvar_annotations=$clinvar_annotations \
--mse_improvements_dir=$mse_improvements_dir \
--nssm_exons=$nssm_exons \
--min_family_size=$min_family_size \
--nssm_vmin=$nssm_vmin \
--nssm_vmax=$nssm_vmax
python3 "$manifest_script" \
--figure_number="S10" \
--figure_panel="C" \
--description="Recall per ∆logit(PSI) bin" \
--manifest_path="$manifest_path" \
--figure_paths="SI_figures/S10_model_improvements/panelCDEFG/density_threshold_binned/proportion_per_logit_range_double_threshold_binned_02.pdf"
python3 "$manifest_script" \
--figure_number="S10" \
--figure_panel="D" \
--description="Exon families in val and test with lower MSE barplot (threshold=0.2)" \
--manifest_path="$manifest_path" \
--figure_paths="SI_figures/S10_model_improvements/panelCDEFG/stacked_barplots/mmsplice_mse_improved_exons_bar_02_val_test.pdf"
python3 "$manifest_script" \
--figure_number="S10" \
--figure_panel="E" \
--description="Exon families in val and test with lower MSE barplot (threshold=1.0)" \
--manifest_path="$manifest_path" \
--figure_paths="SI_figures/S10_model_improvements/panelCDEFG/stacked_barplots/mmsplice_mse_improved_exons_bar_1_val_test.pdf"
python3 "$manifest_script" \
--figure_number="S10" \
--figure_panel="F" \
--description="NSSM for SHOX2 exon 2" \
--manifest_path="$manifest_path" \
--figure_paths="SI_figures/S10_model_improvements/panelCDEFG/SSMs/plots/SHOX2_exon_2.tif"
python3 "$manifest_script" \
--figure_number="S10" \
--figure_panel="G" \
--description="NSSM for SCN5A exon 24" \
--manifest_path="$manifest_path" \
--figure_paths="SI_figures/S10_model_improvements/panelCDEFG/SSMs/plots/SCN5A_exon_24.tif"

