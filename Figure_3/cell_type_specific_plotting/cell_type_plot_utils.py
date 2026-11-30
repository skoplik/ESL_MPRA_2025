import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import os
import sys
import textwrap
from scipy.stats import pearsonr, spearmanr
cell_types = ["HEK293", "HeLa", "K562", "MCF7", "HMC3"]
cell_types2 = ["HEK", "HeLa", "K562", "MCF7", "HMC3"]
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


# derived from MTSplice GitHub
# https://github.com/gagneurlab/MMSplice_MTSplice/blob/master/mmsplice/mtsplice.py
TISSUES = [
    "Retina - Eye", "RPE/Choroid/Sclera - Eye", "Subcutaneous - Adipose",
    "Visceral (Omentum) - Adipose", "Adrenal Gland", "Aorta - Artery",
    "Coronary - Artery", "Tibial - Artery", "Bladder", "Amygdala - Brain",
    "Anterior cingulate - Brain", "Caudate nucleus - Brain",
    "Cerebellar Hemisphere - Brain", "Cerebellum - Brain", "Cortex - Brain",
    "Frontal Cortex - Brain", "Hippocampus - Brain", "Hypothalamus - Brain",
    "Nucleus accumbens - Brain", "Putamen - Brain",
    "Spinal cord (C1) - Brain", "Substantia nigra - Brain",
    "Mammary Tissue - Breast", "EBV-xform lymphocytes - Cells",
    "Leukemia (CML) - Cells", "Xform. fibroblasts - Cells",
    "Ectocervix - Cervix", "Endocervix - Cervix", "Sigmoid - Colon",
    "Transverse - Colon", "Gastroesoph. Junc. - Esophagus",
    "Mucosa - Esophagus", "Muscularis - Esophagus", "Fallopian Tube",
    "Atrial Appendage - Heart", "Left Ventricle - Heart", "Cortex - Kidney",
    "Liver", "Lung", "Minor Salivary Gland", "Skeletal - Muscle",
    "Tibial - Nerve", "Ovary", "Pancreas", "Pituitary", "Prostate",
    "Not Sun Exposed - Skin", "Sun Exposed (Lower leg) - Skin",
    "Ileum - Small Intestine", "Spleen", "Stomach", "Testis", "Thyroid",
    "Uterus", "Vagina", "Whole Blood"
]


class FigureHandler():
    def __init__(self, output_dir):
        self.output_dir = output_dir
    def save(self, plot_name):
        path_prefix = os.path.join(self.output_dir, plot_name)
        plt.savefig(path_prefix + ".png", dpi=300)
        print("Saved:", path_prefix + ".png")
        plt.savefig(path_prefix + ".tif", dpi=300)
        print("Saved:", path_prefix + ".tif")
        plt.savefig(path_prefix + ".pdf", dpi=300)
        print("Saved:", path_prefix + ".pdf")


def get_id_col(df):
    if "Reference" in df:
        return "Reference"
    elif "var_id" in df:
        return "var_id"
    elif "Variant_ID" in df:
        return "Variant_ID"
    elif "Variant ID" in df:
        return "Variant ID"
    raise ValueError("ID column not found for df")


def read_bool(s):
    if isinstance(s, bool):
        return s
    elif isinstance(s, str):
        if s.lower() == "false":
            return False
        elif s.lower() == "true":
            return True
        else:
            raise ValueError(
                f"expected bool input to be 'true' or 'false', got '{s}'"
            )
    t = type(s)
    raise TypeError(
        f"read_bool only accepts inputs of type 'bool' or 'str', got '{t}'"
    )


def read_int(s, default=None):
    if s is None:
        return default
    elif isinstance(s, int):
        return s
    elif isinstance(s, float):
        return int(s)
    elif isinstance(s, str):
        if not s and default is not None:
            return default
        elif not s:
            raise ValueError(
                f"read_int: empty string argument with no default"
            )
        return int(s)
    else:
        t = type(s)
        raise TypeError(
            f"read_int: expected int to be int, float or str, got {t}"
        )


def read_float(s, default=None):
    if s is None:
        return default
    elif isinstance(s, int):
        return s
    elif isinstance(s, float):
        return s
    elif isinstance(s, str):
        if not s and default is not None:
            return default
        elif not s:
            raise ValueError(
                f"read_float: empty string argument with no default"
            )
        return float(s)
    else:
        t = type(s)
        raise TypeError(
            f"read_float: expected float to be int, float or str, got {t}"
        )


def wrap_xlabel(ax, text, frac=0.9):
    fig = ax.figure
    # Ensure renderer exists
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Width of plotting area in pixels
    ax_width = ax.get_window_extent(renderer).width * frac
    words = text.split()
    lines = []
    current = []
    for word in words:
        test = " ".join(current + [word])
        t = ax.text(0, 0, test, fontsize=ax.xaxis.label.get_size())
        width = t.get_window_extent(renderer).width
        t.remove()

        if width <= ax_width:
            current.append(word)
        else:
            lines.append(" ".join(current))
            current = [word]
    lines.append(" ".join(current))
    ax.set_xlabel("\n".join(lines))
    return


def comma_separate(num):
    num_str = str(num)
    comma_str = []
    n = 1
    for i in range(len(num_str) -1, 0, -1):
        comma_str.append(num_str[i])
        if i != len(num_str) - 1 and n % 3 == 0:
            comma_str.append(",")
        n += 1
    comma_str.append(num_str[0])
    return "".join(comma_str[::-1])


def remove_parenthesis(text):
    text = text.replace("(", "")
    text = text.replace(")", "")
    return text


def replace_last(string, pattern, replacement):
    """
    util to replace last pattern of string
    """
    i = string.rfind(pattern)
    if i < 0:
        return string
    left = string[:i]
    right = string[i + 1:]
    return left + replacement + right


def get_tissue_from_cell(cell, tissue_mapping):
    tissues = tissue_mapping[cell]
    tissue_list = ", ".join(tissues)
    tissue_list = replace_last(tissue_list, ",", " and")
    if len(tissues) > 1:
        out = "mean of " + tissue_list 
    else:
        out = tissue_list
    return out


def scatter_ax(
        ax,
        x,
        y,
        color,
        label,
        alpha=0.10,
        s=8,
        set_ylabel=True,
        set_xlabel=True,
        ylim=None,
        xlim=None,
        xlabel="",
        ylabel="",
        fontsize=11,
    ):
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    lim = max(np.abs(np.concatenate([x, y])).max() * 1.05, 1.0)
    if ylim is None:
        ylim = lim
    if xlim is None:
        xlim = lim
    ax.plot([-xlim, xlim], [-ylim, ylim], color="grey", linestyle="--",
            linewidth=1, zorder=1)
    ax.scatter(x, y, s=s, color=color, alpha=alpha,
               rasterized=True, zorder=2)
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-ylim, ylim)
    ax.set_box_aspect(1)
    # ax.set_aspect("equal", adjustable="box")
    xlabel = xlabel if xlabel else "Predicted ∆logit(PSI)"
    ylabel = ylabel if ylabel else "Measured ∆logit(PSI)"
    if set_xlabel:
        ax.set_xlabel(xlabel, fontsize=fontsize-1)
        wrap_xlabel(ax, xlabel, frac=0.9)
    if set_ylabel:
        ax.set_ylabel(ylabel, fontsize=fontsize)
    ax.set_title(label, fontsize=fontsize, pad=4)
    ax.tick_params(axis='both', labelsize=11.5)
    r, r_colors = pearson_str(x, y)
    r_labels = r.split("\n")
    y_pos = 0.95
    for i, text in enumerate(r_labels): 
        ax.text(0.05, y_pos, text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=11,
            color=r_colors[i])
        y_pos -= 0.1
    return


def align_text(text, max_line=20):
    """
    split text into multiple lines of max len 20
    """
    words = text.split(" ")
    words_copy = []
    for w in words:
        word_lines = w.split("\n")
        for wl, word_line in enumerate(word_lines):
            if wl == len(word_lines) - 1:
                words_copy.append(word_line)
            else:
                words_copy.append(word_line+"\n")
    words = words_copy
    lines = []
    curr_line = []
    curr_line_len = 0
    for w in words:
        if w.endswith("\n"):
            added_len = len(w) - 1
        else:
            added_len = len(w) if not curr_line else len(w) + 1
        if w.endswith("\n"):
            curr_line.append(w[:-1])
            lines.append(" ".join(curr_line))
            curr_line = []
            curr_line_len = 0
        elif curr_line_len + added_len > max_line:
            lines.append(" ".join(curr_line))
            curr_line = [w]
            curr_line_len = len(w)
        else:
            curr_line.append(w)
            curr_line_len += added_len
    if curr_line:
        lines.append(" ".join(curr_line))
    return "\n".join(lines)


def pearson_str(x, y):
    if len(x) < 2:
        return "r=NA\nn=0"
    r, pval = pearsonr(x, y)
    rho, _ = spearmanr(x, y)
    n = comma_separate(len(x))
    r_colors = [""] * 4
    r_colors[0] = "black" if r >= 0 else "tab:red"
    r_colors[1] = "black" if rho >= 0 else "tab:red"
    r_colors[2] = "black"
    return f"r=${r:.2f}$\nρ=${rho:.2f}$\nn=${n}$", r_colors
