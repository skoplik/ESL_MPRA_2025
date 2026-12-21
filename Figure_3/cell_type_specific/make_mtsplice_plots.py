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
ESL = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
try:
    import Figure_3
except ModuleNotFoundError:
    sys.path.append(ESL)
    try:
        import Figure_3
    except:
        raise ModuleNotFoundError("Could not import repository root.")


from Figure_3.cell_type_specific.cell_type_plot_utils import (
    cell_types,
    cell_types2,
    FigureHandler,
    align_text,
    comma_separate,
    remove_parenthesis,
    get_tissue_from_cell,
    pearson_str,
    scatter_ax,
    print_cell_rvalues,
)
from Figure_3.cell_type_specific.gtex_tissues import TISSUES, tissue_mapping
from Figure_3.cell_type_specific.mingap import filter_mingap
from Figure_3.file_utils import read_float, read_bool, get_id_col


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
    "var_id_filter_path=",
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
        var_id_filter_path = os.path.join(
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
        var_id_filter_path = opts.get("--var_id_filter_path", "")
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
            raise ValueError("No sequences found that pass mingap filter.")

    # filter contains variant IDs in 'Reference' column
    if var_id_filter_path:
        var_id_filter = pd.read_csv(var_id_filter_path)
        id_col = get_id_col(var_id_filter)
        var_id_filter_set = set(var_id_filter[id_col].to_list())
        mtsplice_predictions_split = mtsplice_predictions_split[
            mtsplice_predictions_split["var_id"].isin(var_id_filter_set)
        ]
        
    figure = FigureHandler(output_dir)
    cell_type_formula = "(variant effect)"

    fig, ax = plt.subplots(
        1, 5,
        constrained_layout=True,
        figsize=(17, baseline_fig_height)
    )
    rvals = []
    rhovals = []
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
        r, rho = scatter_ax(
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
        rvals.append(r)
        rhovals.append(rho)
    print_cell_rvalues(rvals, rhovals, label="MTSplice baseline")
    figure.save(f"mtsplice_baseline_{split}")

    fig, ax = plt.subplots(
        1, 5,
        constrained_layout=True,
        figsize=(17, retrained_fig_height)
    )
    rvals = []
    rhovals = []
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
        r, rho = scatter_ax(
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
        rvals.append(r)
        rhovals.append(rho)

    print_cell_rvalues(rvals, rhovals, label="MTSplice retrained")
    figure.save(f"mtsplice_retrained_{split}")

    logging.info("done")

