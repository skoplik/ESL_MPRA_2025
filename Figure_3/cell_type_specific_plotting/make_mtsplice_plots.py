import os
import getopt
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

from cell_type_plot_utils import (
    cell_types,
    cell_types2,
    TISSUES,
    FigureHandler,
    align_text,
    comma_separate,
    read_float,
    read_bool,
    remove_parenthesis,
    get_tissue_from_cell,
    pearson_str,
    scatter_ax,
    get_id_col,
)


tissue_mapping = {
    "HEK293" : ["Cortex - Kidney"],
    "HeLa" : ["Uterus", "Ectocervix - Cervix", "Endocervix - Cervix"],
    "K562" : ["Leukemia (CML) - Cells"],
    "MCF7" : ["Mammary Tissue - Breast"],
    "HMC3" : [tissue for tissue in TISSUES if "Brain" in tissue] 
}

MINGAP_THRESHOLD = 0.25


def top_two_non_nan(row):
    max1, max2 = -1, -1
    for c, cell in enumerate(cell_types2):
        key = f"{cell}_pooled_psi_clipped"
        if np.isnan(row[key]):
            continue
        elif row[key] > max1:
            max1, max2 = row[key], max1
        elif row[key] > max2:
            max2 = row[key]
    if max1 == -1 or max2 == -1:
        return np.nan
    else:
        return max1 - max2


def bot_two_non_nan(row):
    min1, min2 = 2, 2
    for c, cell in enumerate(cell_types2):
        key = f"{cell}_pooled_psi_clipped"
        if np.isnan(row[key]):
            continue
        elif row[key] < min1:
            min1, min2 = row[key], min1
        elif row[key] < min2:
            min2 = row[key]
    if min1 == 2 or min2 == 2:
        return np.nan
    else:
        return min2 - min1


def check_if_mingap(row):
    diff_max = top_two_non_nan(row)
    diff_min = bot_two_non_nan(row)
    max_diff = np.nanmax([diff_max, diff_min])
    row["is_mingap"] = max_diff >= MINGAP_THRESHOLD
    return row
    

def filter_mingap(df, all_samples_df, reverse=False):
    # psi_cols = [
        # i for i in all_samples_df
        # if "psi" in i
        # and "pooled" in i
        # and "clipped" in i
    # ]
    refs = df["Reference"].tolist()
    split_df = all_samples_df.set_index("Reference").loc[refs]
    is_mingap = split_df.apply(check_if_mingap,axis=1)
    is_mingap = is_mingap.reset_index()["is_mingap"]
    df = df.reset_index()
    if reverse:
        df = df[~is_mingap]
    else:
        df = df[is_mingap]
    return df
    

help_="""
Script to make tsplice plots
(Figure 3)
"""
inputs = [
    "predictions_dir=",
    "output_dir=",
    "split=",
    "mingap_only=",
    "all_samples_path=",
    "fontsize=",
    "baseline_fig_height=",
    "retrained_fig_height=",
    "ref_filter_path=",
    "debug",
    "help",
]
if __name__ == "__main__":
    opts, args = getopt.getopt(sys.argv[1:],"", inputs)
    opts = dict(opts)
    if "--help" in opts:
        print(help_)
        sys.exit(0)
    debug = "--debug" in opts
    if debug:
        predictions_dir = (
            "/storage/yu/Projects/"
            "P000--ESL_continuation/"
            "GitHub/P000--Exon_Skipping_Library/"
            "models/mtsplice_revised/mtsplice_ensemble14/predictions"
        )
        output_dir = (
            "/storage/yu/Projects/"
            "P000--ESL_continuation/Analysis/mtsplice_figures"
        )
        all_samples_path = (
            "/storage/yu/Projects/"
            "P000--ESL_continuation/Figures_SK/"
            "General_preprocessing/output_5_23_2026/"
            "05_23_20261_e-2_ALL_WTS_VARS_NO_DELTAS_with_SI.csv"
        )
        ref_filter_path = os.path.join(
            "/storage", "yu", "Projects",
            "P000--ESL_continuation",
            "Data", "alphagenome",
            "alphagenome_no_train_no_val_refs.csv"
        )
        split = "test"
        fontsize = 15
        baseline_fig_height = 3.3 * 1.2
        retrained_fig_height = 3.3
        mingap_only = False
    else:
        predictions_dir = opts["--predictions_dir"]
        output_dir = opts["--output_dir"]
        split = opts.get("--split", "test")
        mingap_only = read_bool(opts.get("--mingap_only", False))
        all_samples_path = opts.get("--all_samples_path", "")
        ref_filter_path = opts.get("--ref_filter_path", "")
        fontsize = read_float(opts.get("--fontsize", ""), default=11)
        baseline_fig_height = read_float(
            opts.get("--baseline_fig_height", ""),
            default=3.96
        )
        retrained_fig_height = read_float(
            opts.get("--retrained_fig_height", ""),
            default=3.3
        )
        print(opts, flush=True)
    
    mtsplice_predictions_path = os.path.join(
        predictions_dir,
        "mtsplice_predictions_dlogit.csv"
    )
    mtsplice_predictions = pd.read_csv(mtsplice_predictions_path)
    mtsplice_predictions_split = mtsplice_predictions[
        mtsplice_predictions["split"] == split.lower()
    ]
    if mingap_only:
        all_samples = pd.read_csv(all_samples_path)
        mtsplice_predictions_split = filter_mingap(
            mtsplice_predictions_split,
            all_samples,
            reverse=False,
        )
        print("LEN TSPLICE AFTER FILTER", len(mtsplice_predictions_split))
        if len(mtsplice_predictions_split) == 0:
            breakpoint()
    if ref_filter_path:
        ref_filter = pd.read_csv(ref_filter_path)
        ref_filter_set = set(ref_filter["Reference"].to_list())
        mtsplice_predictions_split = mtsplice_predictions_split[
            mtsplice_predictions_split["var_id"].isin(ref_filter_set)
        ]
        

    figure = FigureHandler(output_dir)

    cell_type_formula = "(variant effect)"

    fig, ax = plt.subplots(
        1, 5,
        constrained_layout=True,
        figsize=(17, baseline_fig_height)
    )
    for c, cell in enumerate(cell_types):
        x = mtsplice_predictions_split[f'{cell}_mtsplice_baseline_dlogit']
        y = mtsplice_predictions_split[f'{cell}_true_dlogit']
        if cell =="HMC3":
            label = align_text(f"MTSplice baseline (mean of all brain tissues)", 25)
        else:
            label = align_text(
                f"MTSplice baseline "
                f"({get_tissue_from_cell(cell, tissue_mapping)})",
                25
            )

        # label = "MTSplice baseline\n(CELL)"
        scatter_ax(
            ax=ax[c],
            x=x,
            y=y,
            s=2,
            color="tab:cyan",
            label=label,
            xlabel=f"MTSplice predicted ∆logit(PSI) {cell_type_formula}",
            ylabel=(
                f"Measured ∆logit(PSI)\n"
                f"({cell} {remove_parenthesis(cell_type_formula)})"
            ),
            set_ylabel=True,
            set_xlabel=True,
            xlim=9.3,
            ylim=9.3,
            fontsize=fontsize,
        )
    figure.save(f"mtsplice_baseline_{split}")

    fig, ax = plt.subplots(
        1, 5,
        constrained_layout=True,
        figsize=(17, retrained_fig_height)
    )
    for c, cell in enumerate(cell_types):
        x = mtsplice_predictions_split[f'{cell}_mtsplice_retrained_dlogit']
        y = mtsplice_predictions_split[f'{cell}_true_dlogit']
        xlabel = (
            f"MTSplice predicted ∆logit(PSI) {cell_type_formula}"
        )
        ylabel = align_text(
            f"Measured ∆logit(PSI) {cell_type_formula}",
            25
        )
        scatter_ax(
            ax=ax[c],
            x=x,
            y=y,
            s=2,
            color="tab:blue",
            label=f"MTSplice retrained\n({cell})",
            xlabel=xlabel,
            ylabel=ylabel,
            set_ylabel=True,
            xlim=9.3,
            ylim=9.3,
            fontsize=fontsize,
        )
    figure.save(f"mtsplice_retrained_{split}")

    logging.info("done")

