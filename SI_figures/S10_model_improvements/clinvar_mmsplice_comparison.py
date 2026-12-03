import os
import getopt
import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
from s10_figures import (
    get_all_annotations,
    read_df,
    mse,
    calc_r_with_nan,
    CLINVAR_COLORS,
)


def get_initials(x, sep="_"):
    words = x.split(sep)
    out = []
    for w in words:
        out.append(w[0].upper())
    return "".join(out)


def compute_offset(w, n_filters):
    """
    compute offset from center for 
    n barplots (n_filters)
    where w is the width
    """
    bar = w/n_filters
    pos = 0 - w/2 + bar/2
    offsets = []
    for i in range(n_filters):
        offsets.append(pos)
        pos += bar
    return offsets


help_="""
Compares test set predictions
based on annotation type
"""
inputs = [
    "mmsplice_predictions_path=",
    "clinvar_annotations_path=",
    "output_dir=",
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
        mmsplice_predictions_path = (
            "/storage/yu/Projects/"
            "P000--ESL_continuation/GitHub/"
            "P000--Exon_Skipping_Library/models/"
            "mmsplice_revised/mmsplice139/predictions.csv"
        )
        clinvar_annotations_path = (
            "/storage/yu/Projects/P000--ESL_continuation/"
            "Data/supertable_ClinVar_matched_in_supertable.tsv"
        )
        output_dir = "/storage/yu/Projects/P000--ESL_continuation/Analysis/s10_debug"
    else:
        mmsplice_predictions_path = opts["--mmsplice_predictions_path"]
        clinvar_annotations_path = opts["--clinvar_annotations_path"]
        output_dir = opts["--output_dir"]

    clinvar_annotations = read_df(clinvar_annotations_path)
    mmsplice_predictions = read_df(mmsplice_predictions_path)
    # Clinvar annotation improvements
    _=get_all_annotations(clinvar_annotations)
    clinvar_var_ids = clinvar_annotations['mut_ref'].to_list()
    mmsplice_test_ids = mmsplice_predictions[
        mmsplice_predictions["Split"] == "Test"
    ]["Variant_ID"].to_list()

    possible_annotations = [
        "Benign",
        "Likely_benign",
        "Likely_pathogenic",
        "Pathogenic",
        "Uncertain_significance",
        "Conflicting",
    ]
    y_col = 'True_Delta_Logit'
    base_col = 'Baseline_MMSplice_Predicted_Delta_Logit'
    rt_col = 'Retrained_MMSplice_Predicted_Delta_Logit'
    width = 0.6
    dmse = []
    dpearson = []
    squared_error_base = {}
    squared_error_rt = {}
    offsets = compute_offset(width, len(possible_annotations))
    for i, anno in enumerate(possible_annotations):
        clinvar_rows = clinvar_annotations[
            clinvar_annotations["annotation"] == anno
        ]
        clinvar_ids = set(clinvar_rows["mut_ref"].to_list())
        mmsplice_rows = mmsplice_predictions[
            (mmsplice_predictions["Variant_ID"].isin(clinvar_ids))
            & (mmsplice_predictions["Split"] == "Test")
        ]
        mse_base = mse(mmsplice_rows[base_col], mmsplice_rows[y_col])
        mse_rt = mse(mmsplice_rows[rt_col], mmsplice_rows[y_col])
        squared_error_base[anno] = (mmsplice_rows[base_col] - mmsplice_rows[y_col]) ** 2
        squared_error_rt[anno] = (mmsplice_rows[rt_col] - mmsplice_rows[y_col]) ** 2
        print(anno, f"n = {len(mmsplice_rows[base_col])}")
        print("MSE Baseline ", mse_base)
        print("MSE Retrained", mse_rt)
        dmse.append(mse_rt - mse_base)
        dpearson.append(
            calc_r_with_nan(mmsplice_rows[rt_col], mmsplice_rows[y_col])[0]
            - calc_r_with_nan(mmsplice_rows[base_col], mmsplice_rows[y_col])[0]
        )
        print("dpearson", dpearson[-1])
        print()
        
    colors = [
        CLINVAR_COLORS[anno]
        for anno in possible_annotations
    ]
    keys = [
        get_initials(i)
        for i in possible_annotations
    ]
    fig, ax = plt.subplots(1, figsize=(3.3,3.3))
    bars_dmse = ax.bar(
        [i for i in possible_annotations],
        dmse,
        color=colors,
        edgecolor="black",
        width=width/2,
    )
    ax.set_xticklabels(keys, fontsize=10, rotation=0)
    ax.set_ylabel("∆MSE (Retrained - Baseline)")
    ax.set_title("MMSplice model ∆MSE\nby ClinVar annotation")
    ax.set_box_aspect(1)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "clinvar_bar_mse.png")
    )
        
    
    fig, ax = plt.subplots(1, figsize=(3.3,3.3))
    bars_dpearson = ax.bar(
        [i for i in possible_annotations],
        dpearson,
        color=colors,
        edgecolor="black",
        width=width/2,
    )
    ax.set_xticklabels(keys, fontsize=10, rotation=0)
    ax.set_ylabel("∆Pearson R (Retrained - Baseline)")
    ax.set_title("MMSplice model ∆Pearson R\nby ClinVar annotation")
    ax.set_box_aspect(1)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "clinvar_bar_r.png")
    )
    
    if debug:
        breakpoint()

    logging.info("done")

