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
(Figure S11)
"""
inputs = [
    "predictions_dir=",
    "output_dir=",
    "split=",
    "mingap_only=",
    "all_samples_path=",
    "fontsize=",
    "id_filter_path=",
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
        id_filter_path = os.path.join(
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
        id_filter_path = opts.get("--id_filter_path", "")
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
            raise ValueError("No sequences found that pass mingap filter.")

    # id filter has both variant and references in Reference column
    if id_filter_path:
        ref_filter = pd.read_csv(id_filter_path)
        id_col = get_id_col(ref_filter) 
        ref_filter_set = set(ref_filter[id_col].to_list())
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
    rvals = []
    rhovals = []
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
        r, rho = scatter_ax(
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
        rvals.append(r)
        rhovals.append(rho)
    print_cell_rvalues(rvals, rhovals, label="TSplice baseline")
    figure.save(f"tsplice_baseline_{split}")

    fig, ax = plt.subplots(
        1, 5,
        constrained_layout=True,
        figsize=(17, 4.96)
    )
    rvals = []
    rhovals = []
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
        r, rho = scatter_ax(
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
        rvals.append(r)
        rhovals.append(rho)
    print_cell_rvalues(rvals, rhovals, label="TSplice retrained")
    figure.save(f"tsplice_retrained_{split}")

    logging.info("done")

