import numpy as np
import pandas as pd
cell_types = ["HEK293", "HeLa", "K562", "MCF7", "HMC3"]
cell_types2 = ["HEK", "HeLa", "K562", "MCF7", "HMC3"]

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


def check_if_mingap(row, mingap_threshold=0.25):
    diff_max = top_two_non_nan(row)
    diff_min = bot_two_non_nan(row)
    max_diff = np.nanmax([diff_max, diff_min])
    row["is_mingap"] = max_diff >= mingap_threshold
    return row
    

def filter_mingap(df, all_samples_df, reverse=False):
    assert all_samples_df["Reference"].is_unique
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

