import os
import getopt
import sys
import numpy as np
import datetime
from collections import defaultdict
import matplotlib.pyplot as plt
from matplotlib import colormaps, cm
import matplotlib.colors as mcolors
import matplotlib.patches as patches
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import pandas as pd
import logging
import seaborn as sns
import scipy.stats as stats
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
from scipy.stats import pearsonr, spearmanr

model_comparison = os.path.dirname(__file__)
figure_3 = os.path.dirname(model_comparison)
esl_mpra = os.path.dirname(figure_3)
sys.path.append(esl_mpra)

try:
    from Figure_3.file_utils import read_float
    from Figure_3.cell_type_specific.cell_type_plot_utils import comma_separate, pearson_str
except ModuleNotFoundError as e:
    logging.info("SYS PATH")
    logging.info(sys.path)
    logging.info(f"model_comparison {model_comparison}")
    logging.info(f"FIGURE_3 {figure_3}")
    logging.info(f"ESL_MPRA {esl_mpra}")
    logging.info(f"file {__file__}")
    raise e


def calc_r(x,y):
    slope, intercept, r_value, p_value, std_err = stats.linregress(x,y)
    rho, p_value = stats.spearmanr(x, y)
    return r_value, rho


def parse_filter_file_name(filter_path):
    path, file_ = os.path.split(filter_path)
    file_, extension = file_.split(".")
    return path, file_, extension


def mmsplice_scatterplot(
        x,
        y,
        title,
        scatter_color,
        xlim=None,
        ylim=None,
        fontsizes=None,
    ):
    if xlim is None or ylim is None:
        xlim = np.nanmax([
            np.max(x),
            np.max(y),
            np.abs(np.min(x)),
            np.abs(np.min(y))
        ]) 
        xlim = (-xlim, xlim)
        ylim = xlim

    if fontsizes is None:
        fontsizes = defaultdict(lambda : 11)
    fig, ax = plt.subplots(1,figsize=(3.3,3.3), constrained_layout=True)
    r, rho = calc_r(x, y)
    r_c = "tab:red" if r < 0 else "black"
    rho_c = "tab:red" if rho < 0 else "black"
    r = round(r, 2)
    rho = str(round(rho, 2))
    n = comma_separate(len(x))

    ax.scatter(x, y, alpha=0.2, s=2, color=scatter_color)
    ax.set_title(
        title,
        fontsize=fontsizes["title"]
    )
    ax.set_xlabel(
        "Predicted ∆logit(PSI)",
        fontsize=fontsizes["xlabel"]
    )
    ax.set_ylabel(f"Measured ∆logit(PSI)", fontsize=fontsizes["ylabel"])
    
    x_size = xlim[1] - xlim[0]
    y_size = ylim[1] - ylim[0]
    text_x = xlim[0] + (x_size) * 0.05
    text_y = ylim[1] - (y_size) * 0.05
    ax.text(text_x, text_y,
        f"r={r}",
        horizontalalignment='left',
        verticalalignment='top',
        color=r_c,
        fontsize=fontsizes["label"]
    )
    text_y -= (y_size) * 0.1
    ax.text(text_x, text_y,
        f"ρ={rho}",
        horizontalalignment='left',
        verticalalignment='top',
        color=rho_c,
        fontsize=fontsizes["label"]
    )
    text_y -= (y_size) * 0.1
    ax.text(text_x, text_y,
        f"n={n}",
        horizontalalignment='left',
        verticalalignment='top',
        color="black",
        fontsize=fontsizes["label"]
    )
    ax.set_xlim(xlim[0], xlim[1])
    ax.set_ylim(ylim[0], ylim[1])
    ax.plot(
        [xlim[0], xlim[1]],
        [ylim[0], ylim[1]],
        color="grey",
        linestyle="--",
        linewidth=1,
        zorder=1
    )
    ax.tick_params(axis='both', labelsize=fontsizes["tick"])
    ax.set_aspect(1)
    return fig, ax


def mmsplice_diff_colorbar(base, retr, true, ax, fig):
    fig.set_constrained_layout(True)
    
    mae_base = np.abs(base - true)
    mae_retr = np.abs(retr - true)
    max_val = np.max([
        np.max(true),
        np.abs(np.min(true))
    ])
    pos = ax.get_position()
    fig.set_size_inches(3.3 * 1.3, 3.3)
    cmap = colormaps.get_cmap("coolwarm")
    l, r = -max_val, -max_val + 0.5
    matrix = {}
    diff_max = float("-inf")
    while l < max_val:
        mask = true <= r
        mask = np.logical_and(mask, true >= l)
        if mask.sum() == 0:
            matrix[(l, r)] = 0
            l += 0.5
            r += 0.5
            continue
        retr = np.mean(mae_retr[mask])
        base = np.mean(mae_base[mask])
        diff = retr - base
        matrix[(l, r)] = diff
        diff_max = max(diff_max, np.abs(diff))
        l += 0.5
        r += 0.5
    norm = mcolors.TwoSlopeNorm(
        vmin=-diff_max,
        vcenter=0,
        vmax=diff_max,
    )
    xlim1, xlim2 = ax.get_xlim()


    cax = inset_axes(
        ax,
        width="5%",
        height="100%",
        bbox_to_anchor=(0.05, 0, 1, 1),
        bbox_transform=ax.transAxes,
        borderpad=0,
    )

    cax.set_xlim(0, 1)
    cax.set_ylim(-max_val, max_val)
    num = 0
    for l, r in matrix:
        cax.add_patch(
            patches.Rectangle(
                (0, l),
                1,
                r - l,
                facecolor=cmap(norm(matrix[(l, r)])),
                alpha=1
            )
        )
        num += 1
    cax.set_yticks([])
    cax.set_xticks([])
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)

    cbar = plt.colorbar(sm, ax=ax, shrink=0.4, location="right")
    cbar.outline.set_linewidth(0)
    cbar.set_label(
        "Model ∆MAE (retrained - baseline)"
    )
    return matrix


COLOR = {
    "Baseline":  "#7d51f9",  # bright purple (lum≈0.45)
    "Retrained": "mediumaquamarine",  
}
dlogit_key = 'Δlogit(PSI)'
alpha=0.2
s=3
date = (
    f"{datetime.datetime.now().month}_"
    f"{datetime.datetime.now().day}"
)


help_="""
Make figure 3 panel D/E and S10 panel A
"""
if __name__ == "__main__":
    opts, args = getopt.getopt(sys.argv[1:],"", [
        "predictions_path=",
        "output_dir=",
        "xlabel_fontsize=",
        "ylabel_fontsize=",
        "title_fontsize=",
        "tick_fontsize=",
        "figsize=",
        "filters=",
        "filter_names=",
        "splits=",
        "debug",
        "help",
    ])
    opts = dict(opts)
    print(opts, flush=True)
    if "--help" in opts:
        print(help_)
        sys.exit(0)


    debug = "--debug" in opts
    if debug:
        predictions_path = "/storage/yu/Projects/P000--ESL_continuation/GitHub/P000--Exon_Skipping_Library/models/mmsplice_revised/mmsplice139/predictions.csv"
        output_dir = "/storage/yu/Projects/P000--ESL_continuation/Analysis/mmsplice_retrained/DEBUG"
        filters = [
            "",
            "/storage/yu/Projects/P000--ESL_continuation/all_plots_10_06/filters/mmsplice_valid_and_0-1_reference_psi_excluded.csv"
        ]
        filter_names = [
            "",
            "0-1 PSI excluded"
        ]
        fontsizes = {
            "xlabel" : 15,
            "ylabel" : 15,
            "title" : 15,
            "tick" : 15,
            "label" : 12,
        }
        splits = ["Test"]
    else:
        predictions_path = opts["--predictions_path"]
        output_dir = opts["--output_dir"]
        fontsizes = {
            "xlabel" : read_float(opts.get("--xlabel_fontsize", "11")),
            "ylabel" : read_float(opts.get("--ylabel_fontsize", "11")),
            "title" : read_float(opts.get("--title_fontsize", "11")),
            "tick" : read_float(opts.get("--tick_fontsize", "11")),
            "label" : read_float(opts.get("--label_fontsize", "11")),
        }
        filters = (opts.get("--filters", "")).split(",")
        filter_names = (opts.get("--filter_names", "")).split(",")
        if len(filter_names) < len(filters):
            filter_names = [""] * len(filters)
        splits = (opts.get("--splits", "Test")).split(",")


    def save_plot(plot_name):
        path = os.path.join(output_dir, plot_name)
        plt.savefig(
            path + ".pdf",
            dpi=300,
            # bbox_inches="tight",
            pad_inches="layout"
        )
        print("saved", path + ".pdf")
        plt.savefig(
            path + ".png",
            dpi=300,
            # bbox_inches="tight",
            pad_inches="layout"
        )
        print("saved", path + ".png")
        plt.savefig(
            path + ".tif",
            dpi=300,
            bbox_inches="tight",
            pad_inches="layout"
        )
        print("saved", path + ".tif")
        return


    predictions = pd.read_csv(predictions_path)
    all_ids = set(predictions["Variant_ID"].to_list())
    for split in splits:
        for f, filter_ in enumerate(filters):
            if filter_:
                if not filter_names[f]:
                    _, filter_file, _ = parse_filter_file_name(filter_)
                    filter_name = filter_file.replace("_", " ")
                    filter_file_name = "_" + filter_file
                else:
                    filter_name = filter_names[f]
                    filter_file_name = "_" + filter_name
                    filter_name = filter_name.replace("_", " ")
                filter_id_df = pd.read_csv(filter_)
                filter_id_set = set(filter_id_df["var_id"].to_list())
            else:
                filter_id_set = all_ids
                filter_name = ""
                filter_file_name = ""
            retr = predictions[
                (predictions["Split"] == split)
                & (predictions["Variant_ID"].isin(filter_id_set))
            ]['Retrained_MMSplice_Predicted_Delta_Logit']
            base = predictions[
                (predictions["Split"] == split)
                & (predictions["Variant_ID"].isin(filter_id_set))
            ]['Baseline_MMSplice_Predicted_Delta_Logit']
            true = predictions[
                (predictions["Split"] == split)
                & (predictions["Variant_ID"].isin(filter_id_set))
            ]["True_Delta_Logit"]
            color = COLOR["Baseline"]
            title = f"Baseline MMSplice {dlogit_key}\n{split.lower()} split"
            if filter_name:
                title += f" ({filter_name})"
            mmsplice_scatterplot(base, true, title, color, fontsizes=fontsizes)
            save_plot(f"mmsplice_baseline_{split.lower()}{filter_file_name}")
            color = COLOR["Retrained"]
            title = title.replace("Baseline", "Retrained")
            fig, ax = mmsplice_scatterplot(retr, true, title, color, fontsizes=fontsizes)
            save_plot(f"mmsplice_retrained_{split.lower()}{filter_file_name}")
            mmsplice_diff_colorbar(base, retr, true, ax, fig)
            save_plot(f"mmsplice_mae_barplot_{split.lower()}{filter_file_name}")


    logging.info("done")
