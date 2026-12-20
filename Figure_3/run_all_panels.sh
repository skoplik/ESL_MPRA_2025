#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=bash_outputs/run_all_panels.sh.%J.err
#SBATCH --output=bash_outputs/run_all_panels.sh.%J.out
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

figure_3="$SLURM_SUBMIT_DIR"
manifest_path="$figure_3/../_paper_figure_bundles/MANIFEST.txt"
manifest_script="$figure_3/../_paper_figure_bundles/write_to_manifest.py"

set -e
ensure_tar_gz "$figure_3/filters"
ensure_tar_gz "$figure_3/SpliceAI/spliceai_predictions"
ensure_tar_gz "$figure_3/MMSplice/mmsplice_predictions"
ensure_tar_gz "$figure_3/AlphaGenome/alphagenome_16kb/alphagenome_16kb"
ensure_tar_gz "$figure_3/AlphaGenome/alphagenome_1Mb/alphagenome_1Mb"
ensure_tar_gz "$figure_3/HAL/hal_predictions"
ensure_tar_gz "$figure_3/Pangolin/pangolin_predictions"
ensure_tar_gz "$figure_3/model_retraining/data_splits"
ensure_csv "$figure_3/../Data_Pre-Processing/Post-process_STAR_PSIs/output/merged_05_23_2026.csv"

cd $figure_3/model_comparison
source build_mega_config.sh
script="$figure_3/model_comparison/build_mega_GCF.py"
python3 $script \
--alphagenome_16kb_path="$alphagenome_16kb_path" \
--alphagenome_1Mb_path="$alphagenome_1Mb_path" \
--spliceai_path="$spliceai_path" \
--mmsplice_path="$mmsplice_path" \
--pangolin_data_path="$pangolin_data_path" \
--hal_data_path="$hal_data_path" \
--output_path="$output_path" \
python3 "$manifest_script" \
--figure_number="3" \
--figure_panel="A" \
--description="Schematic of the model inference workflow" \
--manifest_path="$manifest_path" \
--figure_paths="SCHEMATIC-no-plot"

cd $figure_3/panelB
source figure_3_bars_config.sh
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
--SET_PLOT_PARAMS=$SET_PLOT_PARAMS \
--LABEL_ARRANGE_MODE="$LABEL_ARRANGE_MODE"
python3 "$manifest_script" \
--figure_number="3" \
--figure_panel="B" \
--description="Splicing models barplot" \
--manifest_path="$manifest_path" \
--figure_paths="Figure_3/panelB/merged_output/bar_full_model_comparison.pdf"
python3 "$manifest_script" \
--figure_number="3" \
--figure_panel="C" \
--description="Schematic of MMSplice retraining process" \
--manifest_path="$manifest_path" \
--figure_paths="SCHEMATIC-no-plot"

cd $figure_3/panelDE
source figure_3_retrained_config.sh
script="$figure_3/model_comparison/remake_retraining_plots.py"
python3 $script \
--predictions_path=$predictions_path \
--output_dir=$output_dir \
--xlabel_fontsize=$xlabel_fontsize \
--ylabel_fontsize=$ylabel_fontsize \
--title_fontsize=$title_fontsize \
--tick_fontsize=$tick_fontsize \
--figsize=$figsize \
--filters=$filters \
--filter_names=$filter_names \
--splits=$splits
python3 "$manifest_script" \
--figure_number="3" \
--figure_panel="D" \
--description="Retrained MMSplice scatter" \
--manifest_path="$manifest_path" \
--figure_path="Figure_3/panelDE/mmsplice_mae_barplot_test.tif"
python3 "$manifest_script" \
--figure_number="3" \
--figure_panel="E" \
--description="Retrained MMSplice scatter (PSI filtered)" \
--manifest_path="$manifest_path" \
--figure_path="Figure_3/panelDE/mmsplice_mae_barplot_test_0-1_PSI_excluded.tif"

cd $figure_3/panelF
source figure_3_F_config.sh
script="$figure_3/../SI_figures/S3_MMSplice/make_barplots.py"
python3 $script \
--output_dir=$output_dir \
--predictions_path=$predictions_path \
--merged_df_path=$merged_df_path \
--xtick_fontsize=$xtick_fontsize \
--ylabel_fontsize=$ylabel_fontsize \
--title_fontsize=$title_fontsize \
--delta_fontsize=$delta_fontsize \
--legend_fontsize=$legend_fontsize
python3 "$manifest_script" \
--figure_number="3" \
--figure_panel="F" \
--description="Model comparison for SDVs" \
--manifest_path="$manifest_path" \
--figure_path="Figure_3/panelF/baseline_vs_retrained_bar_sdv_mini.pdf"
python3 "$manifest_script" \
--figure_number="3" \
--figure_panel="G" \
--description="Schematic of TSplice and MTSplice retraining and prediction objective for each model" \
--manifest_path="$manifest_path" \
--figure_paths="SCHEMATIC-no-plot"

cd $figure_3/panelHI
source figure_3_mtsplice_config.sh
script="$figure_3/cell_type_specific/make_mtsplice_plots.py"
python3 $script \
--predictions_dir=$predictions_dir \
--output_dir=$output_dir \
--split=$split \
--fontsize=$fontsize \
--baseline_fig_height=$baseline_fig_height \
--retrained_fig_height=$retrained_fig_height \
--var_id_filter_path=$var_id_filer_path
python3 "$manifest_script" \
--figure_number="3" \
--figure_panel="H" \
--description="MTSplice baseline scatter" \
--manifest_path="$manifest_path" \
--figure_path="Figure_3/panelHI/mtsplice_baseline_test.tif"
python3 "$manifest_script" \
--figure_number="3" \
--figure_panel="I" \
--description="MTSplice retrained scatter" \
--manifest_path="$manifest_path" \
--figure_path="Figure_3/panelHI/mtsplice_retrained_test.tif"
