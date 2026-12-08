import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from collections import defaultdict


def split_legend_labels_line(legend_labels):
    for i, label in enumerate(legend_labels):
        split_words = label.split(" ")
        if len(split_words) == 3:
            legend_labels[i] = (
                f"{split_words[0]}\n"
                f"{split_words[1]} {split_words[2]}"
            )
    return legend_labels


def stacked_barplot(
        improved,
        threshold,
        scale="dlogit",
        splits="Test",
        save=True,
        plot_dirs=None,
        plot_name=None,
        y_scale="linear",
        err_func="MSE",
        split_legend=False,
        set_title=True,
        legend_fontsize=5,
    ):


    if plot_dirs is None and save:
        raise ValueError("plot_dirs not provided but save is True")

    sorted_indx = {}
    improved_ = {}
    for split in improved:
        df = improved[split]
        keys = [
            i for i in df
            if "corrected" in i
            and str(threshold) in i
            and "%" not in i
        ]
        df = df[keys + ["gene_exon"]]
        matrix = df.set_index("gene_exon").to_numpy()
        sum_rows = np.sum(matrix, axis=1)
        indexes = np.argsort(sum_rows)
        sorted_indx[split] = indexes
        improved_[split] = df

    fig, ax = plt.subplots(figsize=(3.3, 2.3), constrained_layout=True)
    bottom = [0] * len(splits)
    N = 0
    for i in improved_:
        N = max(N, len(improved_[i]))
    bars_df = defaultdict(list)

    for i in range(N):
        for split in splits:
            indexes = sorted_indx[split]
            back_index = len(indexes) - 1 - i
            if back_index < 0:
                bars_df[split + "_n"].append(0)
                bars_df[split + "_exon"].append("")
                continue
            indx = indexes[len(indexes) - 1 - i]
            row = improved_[split].iloc[indx]
            exon = row["gene_exon"]
            value = row[f"corrected_threshold_{threshold}"]
            bars_df[split + "_n"].append(value)
            if False:
                bars_df[split + "_exon"].append("other")
            else:
                bars_df[split + "_exon"].append(exon)

    color_key = [
        "tab:blue",
        "tab:orange",
        "tab:red",
        "tab:green",
        "tab:brown",
        "tab:purple",
        "tab:pink",
        "tab:cyan",
        "tab:olive",
        "blue",
        "tab:gray",
    ]
    try:
        bars_df = pd.DataFrame(bars_df)
    except ValueError:
        return bars_df


    textures_ref = ['', '\\\\\\', '***', '||', '']
    textures = {}
    for i in range(len(splits)):
        textures[splits[i]] = textures_ref[min(i, len(textures_ref) - 1)]

    split_legend_handle = defaultdict(list)
    split_legend_label = defaultdict(list)
    legend_handles = []
    legend_labels = []
    gray_values = []
    for i, row in bars_df.iterrows():
        if 10 < i < len(bars_df) - 1:
            gray_values = bars_df[[s + "_n" for s in splits]].iloc[i]
            values += gray_values
            continue
        elif i < 10: 
            values = bars_df[[s + "_n" for s in splits]].iloc[i]
            exons = bars_df[[s + "_exon" for s in splits]].iloc[i]
        elif i == 10:
            values = bars_df[[s + "_n" for s in splits]].iloc[i]
            continue
        elif i == len(bars_df) - 1:
            exons = {s + "_exon" : f"Other ({s})" for s in splits} 
        
        colors = ["white"] * len(splits)
        colors[0] = color_key[min(i, len(color_key) - 1)]
        lw = [1] * len(splits)
        lw[0] = 0

        bars = ax.bar(
            splits,
            values,
            bottom=bottom,
            label="",
            color=colors,
            linewidth=lw,
        )
        for j, s in enumerate(splits):
            # rgba_color = bars[j].get_facecolor()
            # rgba_darker = [i * 0.6 for i in rgba_color]
            # bars[j].set_edgecolor(mcolors.to_hex(rgba_darker))
            if j > 0:
                bars[j].set_edgecolor(color_key[min(i, len(color_key) - 1)])
            else:
                bars[j].set_edgecolor("black")
            bars[j].set_hatch(textures[s])
            
            split_legend_handle[s].append(bars[j])
            split_legend_label[s].append(exons[s + "_exon"])
            legend_handles.append(bars[j])
            legend_labels.append(exons[s + "_exon"])
        bottom = [b + v for b, v in zip(bottom, values)]

    # for j, s in enumerate(splits):
    #     split_legend_handle[s].append(bars[j])
    #     split_legend_label[s].append(f"Other ({s})")

    scale_title = scale
    scale_title = scale.replace("d", "Δ")
    scale_title = scale_title.replace("logit", "logit(PSI)")
    scale_title = scale_title.replace("psi", "PSI")

    ax.set_xlabel("Split", fontsize=6)
    ax.set_ylabel(f"Number of variants with\nlower {err_func} in retrained MMSplice", fontsize=6)
    ax.tick_params(axis='both', labelsize=7)
    # if y_scale == "log":
    #     def power_of_ten(x, pos):
    #         return f"$10^{{{int(x)}}}$"
    #     ax.yaxis.set_major_formatter(ticker.FuncFormatter(power_of_ten))
    if set_title:
        fig.suptitle(
            f"MMSplice retrained variants with lower {err_func}\nthan "
            f"baseline MMSplice per exon family,\n"
            f"measured |{scale_title}| > {threshold}", fontsize=8,
            # y=0.98,
            # x=0.72/2,
        )
    if y_scale == "log":
        plt.yscale("log")

    if not split_legend:
        ax.legend(
            legend_handles,
            legend_labels,
            title=f"Exon Family",
            loc="best",
            bbox_to_anchor=(1.02, 1.0),
            fontsize=legend_fontsize,
            title_fontsize=legend_fontsize+1,
        )
    else:
        y = 1.0
        x = 1.0
        legends = []
        n = 0
        for s in split_legend_handle:
            if n == len(split_legend_handle) - 1:
                final = s
                break
            split_legend_label[s] = split_legend_labels_line(split_legend_label[s])
            legend = ax.legend(
                split_legend_handle[s],
                split_legend_label[s],
                title=f"{s.title()} exon family",
                bbox_to_anchor=(x, y),
                fontsize=legend_fontsize,
                title_fontsize=legend_fontsize+1,
            )
            # y -= 0.55
            x += 0.97
            legends.append(legend)
            ax.add_artist(legends[-1])
            n += 1

        split_legend_label[final] = split_legend_labels_line(split_legend_label[final])
        ax.legend(
            split_legend_handle[final],
            split_legend_label[final],
            title=f"{final.title()} exon family",
            bbox_to_anchor=(x, y),
            fontsize=legend_fontsize,
            title_fontsize=legend_fontsize+1,
        )
        
    if plot_name is None:
        plot_name = f"top_exons_mmsplice_{threshold}_{scale}"
    # plt.tight_layout(rect=[0, 0, 0.72, 1])
    # plt.tight_layout()
    if not save:
        return split_legend_handle
    for plot_dir in plot_dirs:
        plot_path = os.path.join(
            plot_dir,
            plot_name
        )
        plt.savefig(plot_path + ".pdf", bbox_inches="tight", dpi=300)
        print("Saved:", plot_path + ".pdf")
        plt.savefig(plot_path + ".tif", bbox_inches="tight", dpi=300)
        print("Saved:", plot_path + ".tif")
        plt.savefig(plot_path + ".png", bbox_inches="tight", dpi=300)
        print("Saved:", plot_path + ".png")
    plt.show()
    plt.close()
    return
