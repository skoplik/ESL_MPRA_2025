import os
import getopt
import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import seaborn as sns
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
pd.set_option("display.max_colwidth",100)
sns.set(style="ticks", color_codes=True)
plt.rcParams["font.weight"] = "normal"
plt.rcParams["axes.labelweight"] = "normal"
plt.rcParams["axes.labelpad"] = 5
plt.rcParams["axes.linewidth"]= 1.5
plt.rcParams["xtick.labelsize"]= 14
plt.rcParams["ytick.labelsize"]= 14
plt.rcParams["xtick.major.size"] = 6
plt.rcParams["ytick.major.size"] = 6
plt.rcParams["xtick.minor.size"] = 3
plt.rcParams["ytick.minor.size"] = 3
plt.rcParams["xtick.minor.width"] = 1
plt.rcParams["ytick.minor.width"] = 1
plt.rcParams["xtick.major.width"] = 1.5
plt.rcParams["ytick.major.width"] = 1.5
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"
plt.rcParams["axes.labelcolor"] = "black"
plt.rcParams["axes.edgecolor"] = "black"
try:
    import cell_type_plot_utils
except ModuleNotFoundError:
    ESL = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    Figure_3 = os.path.join(ESL, "Figure_3")
    cell_plot_dir = os.path.join(Figure_3, "cell_type_specific_plotting")
    sys.path.append(cell_plot_dir)
    try:
        import cell_type_plot_utils
    except ModuleNotFoundError:
        breakpoint()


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


# derived from MTSplice GitHub
# https://github.com/gagneurlab/MMSplice_MTSplice/blob/master/mmsplice/mtsplice.py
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
    

def get_plot_limit(df_x, df_y, x_key, y_key):
    lim = float("-inf")
    for c, cell in enumerate(cell_types):
        cell2 = cell.replace("HEK293", "HEK")
        x = get_cell_col(df_x, f"{cell}{x_key}", cell, cell2)
        y = get_cell_col(df_y, f"{cell}{y_key}", cell, cell2)
        lim = np.nanmax(
            [lim,
            np.max(x),
            np.abs(np.min(x)),
            np.max(y),
            np.abs(np.min(y))]
        )
    lim += 0.1
    return -lim, lim
        


help_="""
Script to make tsplice plots
(Figure S11)
"""
inputs = [
    "predictions_dir=",
    "output_dir=",
    "split=",
    "mingap_only=",
    "all_samples_path=",
    "fontsize=",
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
            "P000--ESL_continuation/Analysis/tsplice_figures"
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
        fontsize = 14
        mingap_only = False
    else:
        predictions_dir = opts["--predictions_dir"]
        output_dir = opts["--output_dir"]
        split = opts.get("--split", "test")
        mingap_only = read_bool(opts.get("--mingap_only", False))
        ref_filter_path = opts.get("--ref_filter_path", "")
        all_samples_path = opts.get("--all_samples_path", "")
        fontsize = read_float(opts.get("--fontsize", ""), 14)
        print(opts, flush=True)
    
    tsplice_predictions_path = os.path.join(
        predictions_dir,
        "tsplice_predictions_dlogit.csv"
    )
    tsplice_predictions = pd.read_csv(tsplice_predictions_path)
    tsplice_predictions_split = tsplice_predictions[
        tsplice_predictions["split"] == split
    ]
    if mingap_only:
        all_samples = pd.read_csv(all_samples_path)
        tsplice_predictions_split = filter_mingap(
            tsplice_predictions_split,
            all_samples,
            reverse=False,
        )
        print("LEN TSPLICE AFTER FILTER", len(tsplice_predictions_split))
        if len(tsplice_predictions_split) == 0:
            breakpoint()
    if ref_filter_path:
        ref_filter = pd.read_csv(ref_filter_path)
        ref_filter_set = set(ref_filter["Reference"].to_list())
        tsplice_predictions_split = tsplice_predictions_split[
            tsplice_predictions_split["Reference"].isin(ref_filter_set)
        ]
    
    figure = FigureHandler(output_dir)

    cell_type_formula = "(cell type effect)"

    fig, ax = plt.subplots(
        1, 5,
        constrained_layout=True,
        figsize=(17, 4.96)
    )
    for c, cell in enumerate(cell_types):
        x = tsplice_predictions_split[f'{cell}_tsplice_baseline_dlogit']
        y = tsplice_predictions_split[f'{cell}_true_dlogit']
        if cell =="HMC3":
            tissue = "mean of all brain tissues"
        else:
            tissue = get_tissue_from_cell(cell, tissue_mapping=tissue_mapping)
        label = align_text(f"TSplice baseline ({tissue})", 25)
        print(label)
        xlabel = (
            f"TSplice predicted ∆logit(PSI) {cell_type_formula}"
        )
        cell_type_formula_no_par = remove_parenthesis(cell_type_formula)
        ylabel = align_text(
            f"Measured ∆logit(PSI)\n({cell} {cell_type_formula_no_par})",
            25
        )
        scatter_ax(
            ax=ax[c],
            x=x,
            y=y,
            s=2,
            color="tab:pink",
            label=label,
            xlabel=xlabel,
            ylabel=ylabel,
            set_ylabel=True,
            set_xlabel=True,
            xlim=2.75,
            ylim=2.75,
            fontsize=fontsize,
        )
    figure.save(f"tsplice_baseline_{split}")

    fig, ax = plt.subplots(
        1, 5,
        constrained_layout=True,
        figsize=(17, 4.96)
    )
    for c, cell in enumerate(cell_types):
        x = tsplice_predictions_split[f'{cell}_tsplice_retrained_dlogit']
        y = tsplice_predictions_split[f'{cell}_true_dlogit']
        xlabel = align_text(
            f"TSplice predicted ∆logit(PSI) {cell_type_formula}"
        )
        ylabel = align_text(
            f"Measured ∆logit(PSI)\n{cell_type_formula}",
            25
        )
        scatter_ax(
            ax=ax[c],
            x=x,
            y=y,
            s=2,
            color="tab:red",
            label=f"TSplice retrained\n({cell})",
            xlabel=xlabel,
            ylabel=ylabel,
            set_ylabel=True,
            set_xlabel=True,
            xlim=2.75,
            ylim=2.75,
            fontsize=fontsize,
        )
    figure.save(f"tsplice_retrained_{split}")

    logging.info("done")

