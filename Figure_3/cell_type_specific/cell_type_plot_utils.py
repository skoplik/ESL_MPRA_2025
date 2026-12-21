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
    return f"{num:,}"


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
        incl_text=True,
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
    r, r_colors, rval, rhoval = pearson_str(x, y)
    r_labels = r.split("\n")
    y_pos = 0.95
    if incl_text:
        for i, text in enumerate(r_labels): 
            ax.text(0.05, y_pos, text,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=11,
                color=r_colors[i])
            y_pos -= 0.1
    return rval, rhoval


def print_cell_rvalues(
        r_values,
        rho_values,
        label="RVALUES",
        subset=None,
    ):
    if subset is None:
        subset = set([
            "HeLa",
            "K562",
            "MCF7",   
        ])
    subset_string = " ".join([i for i in subset])
    subset_string = f"({subset_string})"
    subset_sum = {"r" : 0, "rho" : 0}
    print(label)
    for i in range(len(r_values)):
        print(f"{cell_types[i]}:  r={r_values[i]}, rho={rho_values[i]}")
        if cell_types[i] in subset:
            subset_sum["r"] += r_values[i] 
            subset_sum["rho"] += rho_values[i] 
    print("mean r:", np.mean(r_values)) 
    if len(subset) < 5:
        print(f"mean r {subset_string}:", subset_sum["r"] / len(subset))
    print("mean rho:", np.mean(rho_values)) 
    if len(subset) < 5:
        print(f"mean rho {subset_string}:", subset_sum["rho"] / len(subset))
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
    return f"r=${r:.2f}$\nρ=${rho:.2f}$\nn={n}", r_colors, r, rho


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
