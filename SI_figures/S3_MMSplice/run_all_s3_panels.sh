#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=bash_outputs/run_all_s3_panels.sh.%J.err
#SBATCH --output=bash_outputs/run_all_s3_panels.sh.%J.out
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

figure_s3="$SLURM_SUBMIT_DIR"
figure_3="$figure_s3/../../Figure_3"
manifest_path="$figure_s3/../../_paper_figure_bundles/MANIFEST_SI.txt"
manifest_script="$figure_s3/../../_paper_figure_bundles/write_to_manifest.py"

set -e
ensure_tar_gz "$figure_3/filters"
ensure_csv "$figure_3/model_comparison/model_predictions_GCF.csv"
ensure_csv "$figure_s3/../../Data_Pre-Processing/Post-process_STAR_PSIs/output/merged_05_23_2026.csv"

# note: this is the same config as Figure_3 panelB
cd "$figure_s3/panelAB"
source "$figure_s3/panelAB/figure_s3_models_config.sh"
script="$figure_3/model_comparison/plot_all_models_comparison_MAY.py"
if [[ ! -d "$figure_3/panelB/merged_output" ]]; then
    python3 "$script" \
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
else
    echo "Plots for panelAB already in $figure_3/panelB"
fi
python3 "$manifest_script" \
--figure_number="S3" \
--figure_panel="A" \
--description="All models scatterplot" \
--manifest_path="$manifest_path" \
--figure_paths="Figure_3/panelB/merged_output/general_bench_5panel_scatter_all_mmsplice_valid.pdf"
python3 "$manifest_script" \
--figure_number="S3" \
--figure_panel="B" \
--description="All models scatterplot, 0 or 1 PSI filtered" \
--manifest_path="$manifest_path" \
--figure_paths="Figure_3/panelB/merged_output/general_bench_5panel_scatter_all_mmsplice_valid_0-1_filter.pdf"

cd "$figure_s3/panelCDEF"
source "figure_s3_bars_config.sh"
script="$figure_s3/make_barplots.py"
python3 "$script" \
--output_dir=$output_dir \
--predictions_path=$predictions_path \
--merged_df_path=$merged_df_path \
--xtick_fontsize=$xtick_fontsize \
--ylabel_fontsize=$ylabel_fontsize \
--title_fontsize=$title_fontsize \
--delta_fontsize=$delta_fontsize \
--legend_fontsize=$legend_fontsize
python3 "$manifest_script" \
--figure_number="S3" \
--figure_panel="C" \
--description="MMSplice retraining by SNV transcript location" \
--manifest_path="$manifest_path" \
--figure_paths="SI_figures/S3_MMSplice/panelCDEF/baseline_vs_retrained_bar_transcript.pdf"
python3 "$manifest_script" \
--figure_number="S3" \
--figure_panel="D" \
--description="MMSplice retraining by SNV position" \
--manifest_path="$manifest_path" \
--figure_paths="SI_figures/S3_MMSplice/panelCDEF/baseline_vs_retrained_bar_position.pdf"
python3 "$manifest_script" \
--figure_number="S3" \
--figure_panel="E" \
--description="MMSplice retraining by PSI bin" \
--manifest_path="$manifest_path" \
--figure_paths="SI_figures/S3_MMSplice/panelCDEF/baseline_vs_retrained_bar_psi.pdf"
python3 "$manifest_script" \
--figure_number="S3" \
--figure_panel="F" \
--description="MMSplice retraining by SNV strength" \
--manifest_path="$manifest_path" \
--figure_paths="SI_figures/S3_MMSplice/panelCDEF/baseline_vs_retrained_bar_sdv.pdf"
