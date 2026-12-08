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

try:
    import src.esl
except ModuleNotFoundError:
    ESL = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    Figure_3 = os.path.join(ESL, "Figure_3")
    model_retraining = os.path.join(Figure_3, "model_retraining")
    project = os.path.join(model_retraining, "P000--Exon_Skipping_Library")
    sys.path.append(project)
    try:
        import src.esl
    except ModuleNotFoundError:
        breakpoint()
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

from scipy.stats import pearsonr
from collections import defaultdict
import matplotlib
import seaborn as sns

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
    wrap_xlabel,
)
ontology_terms={
    "HEK293" : "UBERON:0001225", # kidney cortex
    "HeLa" : "EFO:0002791", # HeLa
    "K562" : "EFO:0002067", # K562
    "MCF7" : "EFO:0001203", # MCF7
    "HMC3" : "UBERON:0000955", # brain tissue
}
rev_ontology = {val : key for key, val in ontology_terms.items()}


mtsplice_plotting = os.path.dirname(__file__)
figure_3 = os.path.dirname(mtsplice_plotting)
model_retraining = os.path.join(figure_3, "model_retraining")
project_name = "P000--Exon_Skipping_Library"
PROJECT_ROOT = os.path.join(model_retraining, project_name)
sys.path.append(PROJECT_ROOT)

from src.esl import cell_types, cell_types2
from mtsplice_retraining.model_evaluation.r2_calc import (
    calc_r_with_nan,
)
from src.load_data import load_splits_dir
from src.esl import logit, expit, clip


def filter_df(a, b, col_a=None, col_b=None):
    """
    filter df a baseed on references in b
    """
    if col_a is None:
        col_a = get_id_col(a)
    elif col_b is None:
        col_b = get_id_col(b)
    ref_list = b[col_b].tolist()
    a = a.set_index(col_a).loc[ref_list]
    return a.reset_index()


def get_df_split(df, split):
    if split == "full":
        return df
    return df[df["split"] == split]


def read_df(path):
    if path.endswith(".tsv"):
        return pd.read_csv(path, sep="\t")
    elif path.endswith(".csv"):
        return pd.read_csv(path)
    else:
        raise ValueError(f"Count not read file at {path}")


def read_alphagenome_predictions(
        predictions_dir,
        predictions_file_prefix,
    ):
    predictions_dfs = []
    for i in range(4):
        path = os.path.join(predictions_dir, predictions_file_prefix + f"_split_{i}.tsv")
        predictions_dfs.append(read_df(path))
    predictions = pd.concat(predictions_dfs, ignore_index=True)
    return predictions


def get_psi_key(cell, df):
    if f"{cell}_psi_0_0_min" in df:
        return f"{cell}_psi_0_0_min"
    elif f"{cell}_psi" in df:
        return f"{cell}_psi"
    else:
        return f"{cell}_psi"


def get_ag_cell_dlogits(df):
    ontology_psi_keys = []
    cell_type_psi_keys = []
    for cell in ontology_terms:
        ont = ontology_terms[cell]
        ont_key = get_psi_key(ont, df)
        cell_key = get_psi_key(cell, df)
        assert ont_key in df
        ontology_psi_keys.append(ont_key)
        cell_type_psi_keys.append(cell_key)
        df[get_psi_key(cell, df)] = df[get_psi_key(ont, df)]
        df[f"{cell}_logit"] = df[get_psi_key(ont, df)].apply(logit)
        df[f"{cell}_cell_psi"] = clip(df[get_psi_key(ont, df)])
    all_ontology_keys = []
    for i in df:
        if "psi" in i and i not in cell_type_psi_keys:
            all_ontology_keys.append(i)
    df["logit_cell_mean"] = df[cell_type_psi_keys].apply(clip).mean(axis=1).apply(logit)    
    df["logit_all_mean"] = df[all_ontology_keys].apply(clip).mean(axis=1).apply(logit)
    df["mean_cell_psi"] = df[cell_type_psi_keys].apply(clip).mean(axis=1)
    for cell in cell_types:
        df[f"{cell}_cell_dlogit"] = (
            logit(df[get_psi_key(cell, df)]) - df["logit_cell_mean"]
        )
        df[f"{cell}_cell_dpsi"] = (
            df[get_psi_key(cell, df)] - df["mean_cell_psi"]
        )
    return


def get_ag_var_dlogit(
        df,
        merged_df,
    ):
    var_to_ref = {}
    for i, row in merged_df.iterrows():
        var_id = row["var_id"]
        ref_id = row["ref_id"]
        var_to_ref[var_id] = ref_id
    ref_list = df["Reference"].tolist()
    ref_to_i = {ref : i for i, ref in enumerate(ref_list)}
    dlogits = defaultdict(list)
    dpsi = defaultdict(list)
    deltas = {
        "dlogit" : dlogits,
        "dpsi" : dpsi,
    }
    for i, row in df.iterrows():
        for key in row.keys():
            if "_logit" in key:
                key_new = key.replace("_logit", "_dlogit")
                delta_key = "dlogit"
            elif "_cell_psi" in key:
                key_new = key.replace("_cell_psi", "_dpsi")
                delta_key = "dpsi"
            else:
                continue
            id_ = row["Reference"]
            if id_ not in var_to_ref:
                try:
                    deltas[delta_key][key_new].append(np.nan)
                except AttributeError:
                    breakpoint()
            else:
                ref = var_to_ref[id_]
                j = ref_to_i[ref]
                ref_row = df.iloc[j]
                deltas[delta_key][key_new].append(row[key] - ref_row[key])
    for key in dlogits:
        df[key] = dlogits[key]
    for key in dpsi:
        df[key] = dpsi[key]
    return


def get_cell_col(df, key, cell, cell2):
    if key in df:
        return df[key]
    rep_key = key.replace(cell, cell2)
    if rep_key in df:
        return df[rep_key]
    raise KeyError(key)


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
     

def ag_cell_scatterplot(
        df_x,
        df_y,
        x_key,
        y_key,
        scale_name="∆logit(PSI)",
        effect_name="cell type effect",
        xlim=None,
        ylim=None,
        fontsize=11,
        fig_width=17,
        fig_height=3.3,
    ):
    if xlim is None or ylim is None:
        xlim = get_plot_limit(df_x, df_y, x_key, y_key)
        ylim = xlim
    fig, ax = plt.subplots(
        1,
        5,
        figsize=(fig_width, fig_height),
        constrained_layout=True
    )
    for c, cell in enumerate(cell_types):
        cell2 = cell.replace("HEK293", "HEK")
        x = get_cell_col(df_x, f"{cell}{x_key}", cell, cell2)
        y = get_cell_col(df_y, f"{cell}{y_key}", cell, cell2)
        num_zeros = np.mean(np.logical_and(x == 0, y == 0))
        print(scale_name, cell, num_zeros, "%", flush=True)
        r = calc_r_with_nan(x, y)[0]
        r_c = "tab:red" if r < 0 else "black"
        rho = calc_r_with_nan(x, y, stat="spearman")[0]
        rho_c = "tab:red" if rho < 0 else "black"
        r = round(r, 2)
        rho = str(round(rho, 2))
        n = comma_separate(len(x))

        ax[c].scatter(x, y, alpha=0.2, s=2, color="#ed7a52")
        ax[c].set_title(
            f"AlphaGenome\n({curie_to_biosample[ontology_terms[cell]]})",
            fontsize=fontsize
        )
        xlabel = f"AlphaGenome predicted {scale_name} ({effect_name})"
        ax[c].set_xlabel(
            f"AlphaGenome predicted {scale_name} ({effect_name})",
            fontsize=fontsize
        )
        ax[c].set_ylabel(
            f"Measured {scale_name}\n({cell} {effect_name})",
            fontsize=fontsize
        )
        ax[c].set_box_aspect(1)
        wrap_xlabel(ax[c], xlabel, frac=0.9)
        
        x_size = xlim[1] - xlim[0]
        y_size = ylim[1] - ylim[0]
        text_x = xlim[0] + (x_size) * 0.05
        text_y = ylim[1] - (y_size) * 0.05
        ax[c].text(text_x, text_y,
            f"r=${r}$",
            horizontalalignment='left',
            verticalalignment='top',
            color=r_c,
            fontsize=11,
        )
        text_y -= (y_size) * 0.1
        ax[c].text(text_x, text_y,
            f"ρ=${rho}$",
            horizontalalignment='left',
            verticalalignment='top',
            color=rho_c,
            fontsize=11,
        )
        text_y -= (y_size) * 0.1
        ax[c].text(text_x, text_y,
            f"n=${n}$",
            horizontalalignment='left',
            verticalalignment='top',
            color="black",
            fontsize=11,
        )
        ax[c].set_xlim(xlim[0], xlim[1])
        ax[c].set_ylim(ylim[0], ylim[1])
        ax[c].plot(
            [xlim[0], xlim[1]],
            [ylim[0], ylim[1]],
            color="grey",
            linestyle="--",
            linewidth=1,
            zorder=1
        )
        ax[c].tick_params(axis='both', labelsize=11.5)
    return


inputs = [
    "alphagenome_dir=",
    "alphagenome_file=",
    "tsplice_rt_predictions_path=",
    "mtsplice_rt_predictions_path=",
    "output_dir=",
    "all_samples_path=",
    "merged_df_path=",
    "mtsplice_data_dir=",
    "fontsize=",
    "fig_height=",
    "fig_width=",
    "ref_filter_path=",
    "ag_split_info_path=",
    "split=",
    "debug",
    "help",
]
help_="""
Make figure s10 panel A
"""
if __name__ == "__main__":
    opts, args = getopt.getopt(sys.argv[1:],"", inputs)
    opts = dict(opts)
    if "--help" in opts:
        print(help_)
        sys.exit(0)
    print(opts, flush=True)
    debug = "--debug" in opts
    if debug:
        alphagenome_dir = os.path.join(
            "/storage/yu/Projects/P000--ESL_continuation/GitHub/P000--Exon_Skipping_Library/spliceai_and_ag_testing/alphagenome_predictions/cell_type_specific/all_ontology"
        ) 
        output_dir = (
            "/storage/yu/Projects/P000--ESL_continuation/Analysis/alphagenome_vs_tsplice/DEBUG"
        )
        alphagenome_file = "alphagenome_cell_predictions_all_ontology_junctions_16kb_fill_0"
        tsplice_rt_predictions_path = "/storage/yu/Projects/P000--ESL_continuation/GitHub/P000--Exon_Skipping_Library/models/mtsplice_revised/mtsplice_ensemble14/predictions/tsplice_predictions_dlogit.csv"
        mtsplice_rt_predictions_path = '/storage/yu/Projects/P000--ESL_continuation/GitHub/P000--Exon_Skipping_Library/models/mtsplice_revised/mtsplice_ensemble14/predictions/mtsplice_predictions_dlogit.csv'
        all_samples_path = "/storage/yu/Projects/P000--ESL_continuation/Figures_SK/General_preprocessing/output_5_23_2026/05_23_20261_e-2_ALL_WTS_VARS_NO_DELTAS_with_SI.csv"
        merged_df_path = "/storage/yu/Projects/P000--ESL_continuation/Figures_SK/General_preprocessing/output_5_23_2026/merged_05_23_2026.csv"
        mtsplice_data_dir = "/storage/yu/Projects/P000--ESL_continuation/GitHub/P000--Exon_Skipping_Library/models/data/merged_mm_mt_splice_logit_mtsplice_split2"
        remove_ag_train_val = False
        ag_split_info_path =  os.path.join(
            "/storage", "yu", "Projects",
            "P000--ESL_continuation",
            "Data", "alphagenome", 
            "alphagenome_split_info.csv"
        )
        ref_filter_path = os.path.join(
            "/storage", "yu", "Projects",
            "P000--ESL_continuation",
            "Data", "alphagenome",
            "ag_unseen.csv"
        )
        split = "test"
        fontsize = 11
        fig_height = 3.3
        fig_width = 16.5
    else:
        alphagenome_dir = opts["--alphagenome_dir"]
        output_dir = opts["--output_dir"]
        alphagenome_file = opts["--alphagenome_file"]
        tsplice_rt_predictions_path = opts["--tsplice_rt_predictions_path"]
        mtsplice_rt_predictions_path = opts["--mtsplice_rt_predictions_path"]
        all_samples_path = opts["--all_samples_path"]
        merged_df_path = opts["--merged_df_path"]
        mtsplice_data_dir = opts["--mtsplice_data_dir"]
        split = opts.get("--split", "test")
        ref_filter_path = opts.get("--ref_filter_path", "")
        ag_split_info_path = opts.get("--ag_split_info_path", "")
        fontsize = read_float(opts.get("--fontsize", 11))
        fig_height = read_float(opts.get("--fig_height", ""), 3.3)
        fig_width = read_float(opts.get("--fig_width", ""), 16.5)

    figure = FigureHandler(output_dir)

    usage_predictions = read_alphagenome_predictions(
        alphagenome_dir,
        alphagenome_file
    )
    tsplice_rt_predictions = read_df(tsplice_rt_predictions_path)
    mtsplice_rt_predictions = read_df(mtsplice_rt_predictions_path)
    metadata_path = os.path.join(
        alphagenome_dir,
        'alphagenome_metadata.tsv'
    )
    ag_metadata = read_df(metadata_path)
    all_samples = read_df(all_samples_path)
    merged_df = read_df(merged_df_path)
    mtsplice_metadata = read_df(os.path.join(
            mtsplice_data_dir,
            f"metadata_{split}.csv"
        )
    )    
    tsplice_rt_predictions_test = get_df_split(tsplice_rt_predictions, split)
    mtsplice_rt_predictions_test = get_df_split(mtsplice_rt_predictions, split)

    if ref_filter_path:
        ref_filter = pd.read_csv(ref_filter_path)
        ag_no_train_no_val_refs = ref_filter["Reference"].to_list()
        tsplice_rt_predictions_test = tsplice_rt_predictions_test[
            tsplice_rt_predictions_test["Reference"]
            .isin(ag_no_train_no_val_refs)
        ]
        mtsplice_rt_predictions_test = mtsplice_rt_predictions_test[
            mtsplice_rt_predictions_test["var_id"]
            .isin(ag_no_train_no_val_refs)
        ]

    if debug:
        breakpoint()

    get_ag_cell_dlogits(usage_predictions)
    tsplice_test_refs = tsplice_rt_predictions_test["Reference"].tolist()
    ag_test = usage_predictions.set_index("Reference").loc[tsplice_test_refs]
    ontology = ag_metadata["ontology_curie"]
    sample = ag_metadata["biosample_name"]
    curie_to_biosample = {ont : s for ont, s in zip(ontology, sample)}


    N = len(tsplice_rt_predictions_test)
    C = len(cell_types)
    ag_cell_scatterplot(
        df_x=ag_test,
        df_y=tsplice_rt_predictions_test,
        x_key="_cell_dlogit",
        y_key="_true_dlogit",
        scale_name="∆logit(PSI)",
        effect_name="cell type effect",
        fontsize=fontsize,
        fig_width=fig_width,
        fig_height=fig_height,
    )
    figure.save("alphagenome_cell_dlogit")

    # filter all samples
    psi_keys = [f"{cell}_pooled_psi_clipped" for cell in cell_types]
    psi_keys2 = [f"{cell}_pooled_psi_clipped" for cell in cell_types2]
    all_samples["mean_psi"] = all_samples[psi_keys2].mean(axis=1)
    for cell2 in cell_types2:
        all_samples[f"{cell2}_cell_dpsi"] = (
            all_samples[f"{cell2}_pooled_psi_clipped"]
            - all_samples["mean_psi"]
        )
    all_samples_test = filter_df(
        all_samples,
        tsplice_rt_predictions_test,
        col_a="Reference",
        col_b="Reference",
    )
    ag_cell_scatterplot(
        df_x=ag_test,
        df_y=all_samples_test,
        x_key="_logit",
        y_key="_pooled_logit",
        scale_name="cell logit",
        effect_name="",
        fontsize=fontsize,
        fig_width=fig_width,
        fig_height=fig_height,
    )
    figure.save("alphagenome_cell_logit")

    for cell in cell_types:
        merged_df[f"{cell}_dpsi"] = (
            merged_df[f"{cell}_pooled_psi_clipped"]
            - merged_df[f"{cell}_pooled_psi_clipped_ref"]
        )


    # compute delta logit (and delta psi)
    # and filter to get variant effect on test set
    get_ag_var_dlogit(
        usage_predictions,
        merged_df,
    )
    merged_df_test = filter_df(
        merged_df,
        mtsplice_rt_predictions_test,
        col_a="var_id",
        col_b="var_id",
    )
    ag_mt_test = filter_df(
        usage_predictions,
        mtsplice_rt_predictions_test,
        col_a="Reference",
        col_b="var_id"
    )

    ag_cell_scatterplot(
        df_x=ag_mt_test,
        df_y=merged_df_test,
        x_key="_dlogit",
        y_key="_delta_logit_pooled",
        scale_name="∆logit(PSI)",
        effect_name="variant effect",
        fontsize=fontsize,
        fig_width=fig_width,
        fig_height=fig_height,
    )

    figure.save("alphagenome_variant_cell_dlogit")

    ag_cell_scatterplot(
        df_x=ag_test,
        df_y=all_samples_test,
        x_key="_cell_dpsi",
        y_key="_cell_dpsi",
        scale_name="∆PSI",
        effect_name="cell type effect",
        fontsize=fontsize,
        fig_width=fig_width,
        fig_height=fig_height,
    )
    figure.save("alphagenome_cell_dpsi")

    ag_cell_scatterplot(
        df_x=ag_mt_test,
        df_y=merged_df_test,
        x_key="_dpsi",
        y_key="_dpsi",
        scale_name="∆PSI",
        effect_name="variant effect",
        fontsize=fontsize,
        fig_width=fig_width,
        fig_height=fig_height,
    )
    figure.save("alphagenome_variant_cell_dpsi")
    

    logging.info("done")

