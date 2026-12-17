import pandas as pd
import csv
import numpy as np
from collections import defaultdict
import sys
import os

if __name__ == "__main__":
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    sys.path.append(PROJECT_ROOT)

from src.data_helpers.knapsack.knapsack_helper import (
    get_split_families_balanced_psi
)
from mtsplice_retraining.data_pipeline.mmsplice_data_split import (
    get_split_families_mm
)
from src.data_helpers.knapsack.knapsack2d import (
    knapsack2D,
    traceback2D
)
from src.data_helpers.knapsack.knapsack_helper import (
    find_index_by_value,
    find_index_by_size,
    get_split_families_2D_knapsack
)
from src.data_helpers.nan_handling.nan_helper_tsplice import (
    get_nan_size_psi_and_coverage,
    get_not_nan_num
)
from mtsplice_retraining.data_pipeline.data_split_one_hot_tsplice import (
    get_one_hots_from_splits,
    process_y,
    one_hot_encode_all_mt
)
from src.esl import (
    logit,
    clip,
    cell_types,
    cell_types2,
    SMN2_INTRON6,
    SMN2_INTRON7,
)
from src.load_data import (
    read_csvs,
    process_psi_csv,
    load_splits_dir,
    read_supertable
)
from mmsplice_retraining.data_pipeline.make_mmsplice_data import (
    process_sequences as process_sequences_mm
)
from mmsplice_retraining.data_pipeline.saving import psi_distribution_plot
import pickle
import getopt
import matplotlib.pyplot as plt

cell_type_psi = ['HEK293_PSI', 'HeLa_PSI', 'K562_PSI', 'MCF7_PSI', 'HMC3_PSI']


def save_pickle(data, path, log=True):
    """helper function to save data"""
    with open(path, "wb") as f:
        pickle.dump(data, f)
    if log:
        print("Saved: {path}")
    return


def remove_split_nans(split,
        cell_types_=cell_types2,
        keys=None,
        prefix="",
        suffix=""
    ):
    """
    removes rows with any number of nans
    for a specific cell type key. The keys
    may be either passed in in full or
    build from cell_types_ using a prefix
    and/or a suffix.
    """
    if keys is None:
        if prefix and suffix:
            keys = [prefix + i + suffix for i in cell_types_]
        elif prefix:
            keys = [prefix + i for i in cell_types_]
        elif suffix:
            keys = [i + suffix for i in cell_types_]
        else:
            raise ValueError(
                "Could not identify cell keys "
                "to remove nans from. "
                "Expected prefix, suffix or keys to be passed in."
            )
    num_nans = split[keys].apply(np.isnan).sum(axis=1)
    return split[num_nans == 0]


def mtsplice_distribution_plot(
        train,
        val,
        test,
        data_dir,
        scale="PSI",
        save=True
    ):
    """
    makes plot of distribution of dlogits
    for each cell type for each split.
    """
    # PSI distributions of train, val and test
    fig, ax = plt.subplots(3, 5, figsize=(15, 20))
    for i in range(5):
        ax[0][i].hist(train[:,i])
        ax[0][i].set_title(f"Training Set {cell_types[i]}", fontsize=10)
        ax[0][i].set_xlabel(scale, fontsize=10)
        ax[0][i].set_ylabel("Frequency", fontsize=10)
        ax[1][i].hist(val[:,i])
        ax[1][i].set_title(f"Validation Set {cell_types[i]}", fontsize=10)
        ax[1][i].set_xlabel(scale, fontsize=10)
        ax[1][i].set_ylabel("Frequency", fontsize=10)
        ax[2][i].hist(test[:,i])
        ax[2][i].set_title(f"Test Set {cell_types[i]}", fontsize=10)
        ax[2][i].set_xlabel(scale, fontsize=10)
        ax[2][i].set_ylabel("Frequency", fontsize=10)
    # fig.supxlabel(scale, fontsize = 20)
    # fig.supylabel("Frequency", fontsize = 20)
    fig.suptitle(
        f"Distribution of {scale} Across Data Splits",
        fontsize=20, 
        y=1.01
    )
    save_dist_name = scale.lower().replace(" ", "_")
    plt.tight_layout()
    if save:
        plot_name = f"{save_dist_name}_distribution"
        path = os.path.join(data_dir, plot_name)
        plt.savefig(path + ".pdf", bbox_inches = "tight")
        plt.savefig(path + ".png", bbox_inches = "tight")
    return


def make_metadata(
        split,
        metadata,
        extra_keys=None
    ):
    """
    make new metadata for TSplice
    and MTSplice using keys from
    the MMSplice metadata.
    """
    metadata_new = {}
    if extra_keys is None:
        extra_keys = []
    for e in extra_keys:
        metadata_new[e] = split[e].tolist()
    if "metadata_train" in metadata:
        metadata = metadata["metadata_train"].keys()
    for key in metadata:
        if key in split:
            metadata_new[key] = split[key].tolist()
        elif key.endswith("len"):
            metadata_new[key] = split[key.split("_")[0]].apply(len).tolist()
    return pd.DataFrame(metadata_new)


def split_all_samples_df(
        all_samples_df, 
        train_fams,
        val_fams,
        test_fams,
        train_refs,
        val_refs,
        test_refs
    ):
    """
    separate references from variants
    using all_samples_df as input.
    Does so separately for each split
    using the MMSplice splits.
    """
    train_eids = set([i[2] for i in train_fams])
    val_eids   = set([i[2] for i in val_fams])
    test_eids  = set([i[2] for i in test_fams])
    if "num_nans" not in all_samples_df:
        all_samples_df["num_nans"] = all_samples_df[
            [
                f"{c}_pooled_psi_clipped"
                for c in cell_types2
            ]
        ].isna().sum(axis = 1)
    samples_train = all_samples_df[
        all_samples_df["event_id_161"]
        .isin(train_eids)
    ]
    samples_val = all_samples_df[
        (all_samples_df["event_id_161"].isin(val_eids)) 
        & (all_samples_df["num_nans"] == 0)
    ]
    samples_test = all_samples_df[
        (all_samples_df["event_id_161"].isin(test_eids))
        & (all_samples_df["num_nans"] == 0)
    ]
    train_refs_set = set(train_refs)
    val_refs_set = set(val_refs)
    test_refs_set = set(test_refs)
    samples_train2 = all_samples_df[
        all_samples_df["Reference"]
        .isin(train_refs_set)
    ]
    samples_val2 = all_samples_df[
        all_samples_df["Reference"]
        .isin(val_refs_set)
    ]
    samples_test2 = all_samples_df[
        all_samples_df["Reference"]
        .isin(test_refs_set)
    ]
    samples_train_combined = pd.concat([samples_train, samples_train2])
    samples_val_combined = pd.concat([samples_val, samples_val2])
    samples_test_combined = pd.concat([samples_test, samples_test2])
    return (
        samples_train_combined,
        samples_val_combined,
        samples_test_combined
    )


def get_mmsplice_split(
        merged_PSI_cov_logit_df,
        in_all_cells_matchedrefvar,
        splice_vs_super_double_variants
    ):
    (train_mm,
    val_mm,
    test_mm) = get_split_families_mm(
        merged_PSI_cov_logit_df,
        splice_vs_super_double_variants
    )
    return train_mm, val_mm, test_mm


def merged_df_to_all_cells_df(df):
    """
    Changes df in the format (ref_id, var_id) for each row
    into separate ref_id rows, where snp may be none
    Useful for training non-variant effect models (e.g.
    TSplice)
    """
    ref_suffix = "_ref"

    # Identify columns
    ref_value_cols = [c for c in df.columns if c.endswith(ref_suffix)]
    base_cols = [c[:-len(ref_suffix)] for c in ref_value_cols]

    var_value_cols = base_cols

    shared_cols = [
        c for c in df.columns
        if c not in ref_value_cols
        and c not in var_value_cols
        and c not in ["ref_id", "var_id"]
    ]

    # --- reference rows ---
    ref_df = df[["ref_id"] + ref_value_cols + shared_cols].copy()
    ref_df = ref_df.rename(columns={"ref_id": "Reference"})
    ref_df = ref_df.rename(columns=dict(zip(ref_value_cols, base_cols)))
    ref_df["snp"] = "none"
    ref_df = ref_df.drop_duplicates(subset=["Reference", "intron1_len"])

    # --- variant rows ---
    var_df = df[["var_id"] + var_value_cols + shared_cols].copy()
    var_df = var_df.rename(columns={"var_id": "Reference"})

    # Concatenate
    return pd.concat([ref_df, var_df], ignore_index=True)


def find_samples_to_add(all_samples_df, metadata, drop_nan = True):
    """
    Searches existing families from MMSplice splits
    and add samples from that family to the correct split.
    Specifically, if a sample from MMSplice is dropped 
    for whatever reason (e.g. variant was outside the scoring
    window), it may be added here.

    drop_nan is used for val and test splits, where only 
    samples without nans are allowed
    """
    samples_to_add = []
    grouped_metadata = metadata.groupby("event_id_161").groups
    grouped_df = all_samples_df.groupby("event_id_161").groups
    var_ids = metadata["var_id"].tolist()
    eids = metadata["event_id_161"].tolist()
    for event_id in metadata["event_id_161"].drop_duplicates():
        mm_splice_samples = set(
            metadata.iloc[grouped_metadata[event_id]]
            ["var_id"]
            .tolist()
        )
        remaining = (
            all_samples_df.iloc[grouped_df[event_id]]
            ["Reference"]
            .tolist()
        )
        remainin_psi = (
            all_samples_df.iloc[grouped_df[event_id]]
            [[
                f"{c}_pooled_psi_clipped"
                for c in cell_types2
            ]]
        )
        num_nans = remainin_psi.isna().sum(axis = 1).tolist()
        snps_by_family = (
            all_samples_df.iloc[grouped_df[event_id]]
            ["snp"]
            .tolist()
        )
        for s in range(len(remaining)):
            if (
                remaining[s] not in mm_splice_samples 
                and (
                    (num_nans[s] == 0) or not drop_nan
                )
                and (num_nans[s] < 5)
            ):
            
                samples_to_add.append(remaining[s])
    return samples_to_add


def check_for_new_fams_tsplice(split_df, metadata):
    """
    see if all_samples_df has families
    not originally in MMSplice dataset
    (e.g. those without a reference)
    """
    mmsplice_eids = []
    for i in metadata:
        mmsplice_eids += metadata[i]["event_id_161"].tolist()
    mmsplice_eids_unique = set(mmsplice_eids)
    split_df_eids = split_df["event_id_161"].tolist()
    new_eids = []
    for eid in split_df_eids:
        if eid not in mmsplice_eids_unique:
            new_eids.append(eid) 
    return new_eids


def update_tsplice_split_from_metadata(
        all_samples_df,
        metadata,
        split_df
    ):
    """
    Uses metadata and all_samples_df
    to get extra samples:
        A. Families with a NaN reference or all NaN variants
        B. Variants where snp was outside the MMSplice scoring window
    If the number of samples to be added allows 
    for further splitting families,
    (i.e. samples from B didn't unbalance the splits too much)
    knapsack will be re-run to optimize coverage

    all_samples_df -> NO_DELTAS dataframe, 
                      including samples with NaN variant effect
    metadata -> a dictionary with keys 
                'metadata_train', 'metadata_val', 'metadata_test'
                where each is a pandas dataframe
                with metadata about a split
    """
    event_ids = set()
    grouped_full = all_samples_df.groupby("event_id_161").groups
    test_samples_to_add = []
    val_samples_to_add = []
    train_samples_to_add = []

    test_samples_to_add = find_samples_to_add(
        all_samples_df,
        metadata["metadata_test"]
    )
    val_samples_to_add = find_samples_to_add(
        all_samples_df,
        metadata["metadata_val"]
    )
    train_samples_to_add = find_samples_to_add(
        all_samples_df,
        metadata["metadata_train"],
        drop_nan = False
    )
    test_samples_to_add = list(dict.fromkeys(test_samples_to_add))
    val_samples_to_add = list(dict.fromkeys(val_samples_to_add))
    train_samples_to_add = list(dict.fromkeys(train_samples_to_add))

    if len(val_samples_to_add) < len(test_samples_to_add):
        val_samples_needed = len(test_samples_to_add) - len(val_samples_to_add)
        test_samples_needed = 0
    elif len(test_samples_to_add) < len(val_samples_to_add):
        test_samples_needed = len(val_samples_to_add) - len(test_samples_to_add)
        val_samples_needed = 0

    train_set = set(metadata["metadata_train"].event_id_161.tolist())
    val_set = set(metadata["metadata_val"].event_id_161.tolist())
    test_set = set(metadata["metadata_test"].event_id_161.tolist())
    
    train_split = split_df[split_df["event_id_161"].isin(train_set)]
    val_split = split_df[split_df["event_id_161"].isin(val_set)]
    test_split = split_df[split_df["event_id_161"].isin(test_set)]

    train_size = len(train_split)
    val_size = len(val_split)
    test_size = len(test_split)

    missing_fams = check_for_new_fams_tsplice(all_samples_df, metadata)
    missing_fams_set = set(missing_fams)
    extra_families_df = all_samples_df[
        all_samples_df["event_id_161"]
        .isin(missing_fams_set)
    ]
    extra_families_ref_set = set(extra_families_df["Reference"].tolist())
    extra_families = (
        extra_families_df
        .groupby("event_id_161")
        .apply(get_nan_size_psi_and_coverage)
    )
    extra_families_list = [
        (
            i[1][0],
            i[1][1],
            i[0],
            i[1][2],
            i[1][3],
            i[1][4],
            i[1][5]
        )
        for i in extra_families.items()
    ]
    snps = all_samples_df["snp"].tolist()
    eid = all_samples_df["event_id_161"].tolist()
    i1 = all_samples_df["intron1_size"].tolist()
    vals = all_samples_df[cell_type_psi].reset_index()
    is_none = {}
    for i in range(len(snps)):
        if snps[i] == "none":
            is_none[eid[i]] = np.sum(np.isnan(vals.iloc[i]))

    snps_set = (
        extra_families_df
        .groupby("event_id_161")
        ["snp"]
        .apply(set)
    )

    snps_set = {i[0] : i[1] for i in snps_set.items()}

    no_ref = []
    has_ref= []
    for i in extra_families_list:
        if "none" in snps_set[i[2]]:
            has_ref.append(i)
        else:
            no_ref.append(i)

    no_ref_families_no_nan = [
        (
            i[4],
            i[5],
            i[2],
            i[3],
            i[6],
            i[0],
            i[1]
        ) 
        for i in no_ref
        if i[4] > 0
    ]
    no_ref_families_all_nan = [i for i in no_ref if i[4] == 0]

    total_extra_size = sum(i[0] for i in no_ref)
    extra_non_nan_size = sum(i[0] for i in no_ref_families_no_nan)

    train_t_initial = [
        i for i in extra_families_list
        if i[4] == 0
    ]
    train_size += sum([i[0] for i in train_t_initial])
    # prepare samples for knapsack
    extra_families_list = [
        i for i in extra_families_list
        if i[4] != 0
    ]
    test_t, val_t, train_t = get_split_families_balanced_psi(
        extra_families_list,
        proportions=None,
        size_index=4,
        cov_index=5,
        score_index=5,
        pool_sizes={"test" : 0.33, "val" : 0.32},
        num_hits=1,
        A=4,
        B=6,
        balance_psi=True,
        fam_size_has_ref=True
    )
    train_t += train_t_initial
    return (
        train_t,
        val_t,
        test_t,
        train_samples_to_add,
        val_samples_to_add,
        test_samples_to_add
    )


def compute_variant_cell_logit(df):
    """
    Compute cell logits and 
    delta logits (cell - mean cell)
    according to TSplice paper
    (e.g. logit(mean) rather than mean(logit))
    (see https://doi.org/10.1101/2020.06.07.138453).
    """
    if "HEK_pooled_logit" in df:
        cell_types_ = cell_types2
    elif "HEK293_pooled_logit" in df:
        cell_types_ = cell_types
    else:
        raise ValueError("Neither HEK nor HEK293 logit found in df columns.")
    df["mean_cell_psi"] = df[[
        f"{cell}_pooled_psi_clipped"
        for cell in cell_types_
    ]].mean(axis=1)
    df["mean_cell_psi_ref"] = df[[
        f"{cell}_pooled_psi_clipped_ref"
        for cell in cell_types_
    ]].mean(axis=1)
    df["logit_mean_cell"] = df["mean_cell_psi"].apply(logit)
    df["logit_mean_cell_ref"] = df["mean_cell_psi_ref"].apply(logit)
    for cell in cell_types_:
        df[f"{cell}_cell_dlogit"] = (
            df[f"{cell}_pooled_logit"]
            - df["logit_mean_cell"]
        )
        df[f"{cell}_cell_dlogit_ref"] = (
            df[f"{cell}_pooled_logit_ref"]
            - df["logit_mean_cell_ref"]
        )
        df[f"{cell}_dlogit"] = (
            df[f"{cell}_pooled_logit"]
            - df[f"{cell}_pooled_logit_ref"]
        )
    return df


def compute_cell_logit(df):
    """
    Compute cell logits and 
    delta logits (cell - mean cell)
    according to TSplice paper
    (e.g. logit(mean) rather than mean(logit))
    (see https://doi.org/10.1101/2020.06.07.138453).
    Separately from variant logit since it uses 
    different keys.
    """
    if "HEK_pooled_psi_clipped" in df:
        cell_types_ = cell_types2
    elif "HEK293_pooled_psi_clipped" in df:
        cell_types_ = cell_types
    else:
        raise ValueError("neither HEK nor HEK293 found in df columns.")
    df["mean_cell_psi"] = df[[
        f"{cell}_pooled_psi_clipped"
        for cell in cell_types_
    ]].mean(axis=1)
    df["logit_mean_cell"] = df["mean_cell_psi"].apply(logit)
    for cell in cell_types_:
        df[f"{cell}_cell_dlogit"] = (
            df[f"{cell}_pooled_logit"]
            - df["logit_mean_cell"]
        )
    return df
        

def process_sequences_mt(exon, intron1, intron2):
    """
    separate full sequences 
    (161 variable region + SMN2 introns)
    into inputs for TSplice model
    and for the MMSplice model (hence, MTSplice)
    (see https://doi.org/10.1101/2020.06.07.138453
    https://biorxiv.org/lookup/doi/10.1101/438986).
    """
    original_sizes = (len(exon), len(intron1), len(intron2))
    if len(exon) < 100:
        exon_L = exon + "m"*(100-len(exon))
        exon_R = "m"*(100-len(exon)) + exon
    else:
        exon_L = exon[:100]
        exon_R = exon[-100:]
    assert len(exon_L) == len(exon_R) == 100
    if len(intron1) + len(SMN2_INTRON6) < 300: # if intron is really short
        padding = 300 - len(intron1) - len(SMN2_INTRON6)
        intron1 = "N" * padding + SMN2_INTRON6 + intron1
    elif len(intron1) < 300:
        intron1 = (SMN2_INTRON6 + intron1)[-300:]
    if len(intron2) < 300:
        intron2 = (intron2 + SMN2_INTRON7)[:300]
    if len(intron1) > 300:
        intron1 = intron1[-300:]
    if len(intron2) > 300:
        intron2 = intron2[:300]
    assert len(intron1) == len(intron2) == 300, (
        f"Expected processed introns 1, 2 to be of size "
        f"300, 300 but got {len(intron1)},  {len(intron2)}. "
        f"The original inputs to process_sequences_mt has "
        f"the following sizes: exon size = {original_sizes[0]}, "
        f"intron1 size = {original_sizes[1]}, "
        f"intron2 size = {original_sizes[2]}"
    )
    seqL = intron1 + exon_L
    seqR = exon_R + intron2
    return seqL, seqR


def prepare_tsplice_seqs(df):
    """
    separate full sequences 
    (161 variable region + SMN2 introns)
    into inputs for TSplice model
    (see https://doi.org/10.1101/2020.06.07.138453).
    """
    seqL, seqR = process_sequences_mt(
        exon=df["exon"],
        intron1=df["intron1"],
        intron2=df["intron2"],
    )
    df["seqL"] = seqL
    df["seqR"] = seqR
    return df


def prepare_tsplice_ref_seqs(df):
    """
    separate full sequences 
    (161 variable region + SMN2 introns)
    into inputs for TSplice model
    (see https://doi.org/10.1101/2020.06.07.138453).
    """
    seqL_ref, seqR_ref = process_sequences_mt(
        exon=df["exon_ref"],
        intron1=df["intron1_ref"],
        intron2=df["intron2_ref"],
    )
    df["seqL_ref"] = seqL_ref
    df["seqR_ref"] = seqR_ref
    return df


def prepare_mmsplice_seqs(df):
    """
    separate full sequences 
    (161 variable region + SMN2 introns)
    into inputs for MMSplice model
    (see https://biorxiv.org/lookup/doi/10.1101/438986).
    """
    (acceptor_intron,
    acceptor,
    exon,
    donor,
    donor_intron) = process_sequences_mm(
        exon=df["exon"],
        intron1=df["intron1"],
        intron2=df["intron2"],
    )
    df["acceptor_intron"] = acceptor_intron
    df["acceptor"] = acceptor
    df["donor"] = donor
    df["donor_intron"] = donor_intron
    (acceptor_intron_ref,
    acceptor_ref,
    exon_ref,
    donor_ref,
    donor_intron_ref) = process_sequences_mm(
        exon=df["exon_ref"],
        intron1=df["intron1_ref"],
        intron2=df["intron2_ref"],
    )
    df["acceptor_intron_ref"] = acceptor_intron_ref
    df["acceptor_ref"] = acceptor_ref
    df["donor_ref"] = donor_ref
    df["donor_intron_ref"] = donor_intron_ref
    return df


def remake_data(opts):
    """
    Function to check data inputs exist and remake data 
    if splits not provided or not found.
    """
    err = []
    if "--merged_data_path" not in opts:
        err.append("merged_data_path")
    if "--all_samples_path" not in opts:
        err.append("all_samples_path")
    if "--mmsplice_data_dir" not in opts:
        err.append("mmsplice_data_dir")
    if err:
        err_msg = (
            "Could not find tsplice data splits."
            + " Attempted to remake data, but "
            + ",".join(err)
            + " are missing from inputs."
        )
        raise ValueError(err_msg)    
    merged_data_path = opts["--merged_data_path"]
    all_samples_path = opts["--all_samples_path"]
    mmsplice_data_dir = opts["--mmsplice_data_dir"]
    tsplice_data, mtsplice_data = tsplice_data_pipeline3(
        merged_data_path,
        all_samples_path,
        mmsplice_data_dir,
        tsplice_output_dir="",
        mtsplice_output_dir="",
        save_tsplice_data=False,
        save_mtsplice_data=False,
        debug=False,
    )
    return tsplice_data, mtsplice_data


def tsplice_data_pipeline3(
        merged_data_path,
        all_samples_path,
        mmsplice_data_dir,
        tsplice_output_dir,
        mtsplice_output_dir,   
        save_tsplice_data=True,
        save_mtsplice_data=True,
        debug=False,
    ):
    """
    main pipeline to get tsplice and mtsplice
    one hot sequences and delta logit values and
    metadata.

    merged_data_path: 
        variant-reference pair data.
    all_samples_path:
        data where not all variants
        have a reference.
    mmsplice_data_dir:
        original dataset containing mmsplice splits
        this is necessary to keep families in the
        correct splits (MTSplice uses MMSplice)
        if we add non-matched samples to the TSplice
        training.
    tsplice_output_dir:
        will write x_train.p, x_val.p, x_test.p
        y_train.p, y_val.p, y_test.p and metadata:
        metadata_train.csv,
        metadata_val.csv,
        metadata_test.csv
        the x pickles has the one hot encoded sequences
        (a list of numpy arrays)
        and the y pickles contain the target variable
        (in dlogit cell - mean cell scale).
        Metadata contains information about each sample.
    mtsplice_output_dir:
        same as tsplice_output_dir but for mtsplice data.
        The target variable is in variant dlogit
        (variant - reference logit for each cell). 
    save_tsplice_data, save_mtsplice_data:
        whether or not to actually save the data to the 
        respective directories. Should only be false if
        remake_data is called (or if called manually).
    debug:
        enable breakpoints.
    """
    merged_df = pd.read_csv(merged_data_path)
    print("read merged_df")
    all_samples_df = pd.read_csv(all_samples_path)
    all_samples_df["Avg_PSI"] = all_samples_df[[
        f"{c}_pooled_psi_clipped"
        for c in cell_types2
    ]].mean(axis=1)
    all_samples_df["Avg_coverage"] = all_samples_df[[
        f"{c}_total_pooled"
        for c in cell_types2
    ]].mean(axis=1)
    for c in cell_types2:
        all_samples_df[f"{c}_PSI"] = all_samples_df[f"{c}_pooled_psi_clipped"]
    all_samples_df["HEK293_PSI"] = all_samples_df["HEK_pooled_psi_clipped"]
    all_samples_df["intron1_size"] = all_samples_df["intron1"].apply(len)
    all_samples_df["num_nans"] = all_samples_df[[
        f"{c}_pooled_psi_clipped"
        for c in cell_types2
    ]].isna().sum(axis=1)
    all_samples_df = compute_cell_logit(all_samples_df)
    print("read all samples df")
    merged_df = compute_variant_cell_logit(merged_df)
    print("computed cell logits")
    split_df = merged_df_to_all_cells_df(merged_df)
    print("made split df")
    result, metadata = load_splits_dir(mmsplice_data_dir, extension=".csv")
    print("loaded mmsplice data")
    # samples to add
    (train_t,
    val_t,
    test_t, 
    train_samples_to_add,
    val_samples_to_add, 
    test_samples_to_add) = update_tsplice_split_from_metadata(
        all_samples_df,
        metadata,
        split_df
    )
    print("got extra samples from knapsack")
    train_samples_all = (
        train_samples_to_add
        + metadata["metadata_train"]["var_id"].tolist()
        + metadata["metadata_train"]["ref_id"].tolist()
    )
    val_samples_all = (
        val_samples_to_add
        + metadata["metadata_val"]["var_id"].tolist()
        + metadata["metadata_val"]["ref_id"].tolist()
    )
    test_samples_all = (
        test_samples_to_add
        + metadata["metadata_test"]["var_id"].tolist()
        + metadata["metadata_test"]["ref_id"].tolist()
    )
    (train_split, 
    val_split,
    test_split) = split_all_samples_df(
        all_samples_df=all_samples_df,
        train_fams=train_t,
        val_fams=val_t,
        test_fams=test_t,
        train_refs=train_samples_all,
        val_refs=val_samples_all,
        test_refs=test_samples_all,
    )    

    if debug:
        breakpoint()
        " check remove nans tsplice "

    val_split = remove_split_nans(val_split, suffix="_cell_dlogit")
    test_split = remove_split_nans(test_split, suffix="_cell_dlogit")

    print("got splits")
    train_split = train_split.apply(prepare_tsplice_seqs, axis=1)
    val_split = val_split.apply(prepare_tsplice_seqs, axis=1)
    test_split = test_split.apply(prepare_tsplice_seqs, axis=1)

    tsplice_seqs = ["seqL", "seqR"]
    tsplice_ref_seqs = [i + "_ref" for i in tsplice_seqs]
    seqs = {"train" : {}, "val" : {}, "test" : {}}
    for i in tsplice_seqs:
        seqs["train"][i] = train_split[i].tolist()
        seqs["val"][i] = val_split[i].tolist()
        seqs["test"][i] = test_split[i].tolist()

    metadata_t = {}
    metadata_t["metadata_train"] = make_metadata(
        train_split,
        metadata,
        ["Reference", "wt_reference"]
    )
    metadata_t["metadata_val"] = make_metadata(
        val_split,
        metadata,
        ["Reference", "wt_reference"]
    )
    metadata_t["metadata_test"] = make_metadata(
        test_split,
        metadata,
        ["Reference", "wt_reference"]
    )
    print("made metadata")

    tsplice_one_hots = one_hot_encode_all_mt(
        train=seqs["train"],
        val=seqs["val"],
        test=seqs["test"],
        split_ref_and_var=False
    )
    print("got tsplice one hots")
    
    y_tsplice = {}

    y_tsplice["train_y"] = train_split[[
        f"{cell}_cell_dlogit"
        for cell in cell_types2
    ]].to_numpy()
    y_tsplice["val_y"]   = val_split[[
        f"{cell}_cell_dlogit"
        for cell in cell_types2
    ]].to_numpy()
    y_tsplice["test_y"]  = test_split[[
        f"{cell}_cell_dlogit" for cell in cell_types2
    ]].to_numpy()

    if debug:
        breakpoint()
        " check scale tsplice "

    tsplice_cell_means = {}
    tsplice_cell_means["train"] = train_split["mean_cell_psi"].to_numpy()
    tsplice_cell_means["train"] = np.reshape(
        tsplice_cell_means["train"],
        (len(tsplice_cell_means["train"]), 1)
    ) 
    tsplice_cell_means["val"] = val_split["mean_cell_psi"].to_numpy()
    tsplice_cell_means["val"] = np.reshape(
        tsplice_cell_means["val"],
        (len(tsplice_cell_means["val"]), 1)
    ) 
    tsplice_cell_means["test"] = test_split["mean_cell_psi"].to_numpy()
    tsplice_cell_means["test"] = np.reshape(
        tsplice_cell_means["test"],
        (len(tsplice_cell_means["test"]), 1)
    ) 
     
    tsplice_data_dir = tsplice_output_dir
    if not os.path.exists(tsplice_data_dir):
        print(f"creating tsplice_data_dir (tsplice_data_dir)")
        os.mkdir(tsplice_data_dir)
    tsplice_data = {}
    for d in ("train", "val", "test"):
        tsplice_cell_mean = [tsplice_cell_means[d]]

        out_key_x = f"x_{d}"
        out_key_y = f"y_{d}"
        out_key_m = f"metadata_{d}"

        data_x = [
            tsplice_one_hots[f"{d}_{seq}"]
            for seq in tsplice_seqs
        ] + tsplice_cell_mean
        data_y = y_tsplice[f"{d}_y"]
        data_m = metadata_t[out_key_m]
        assert len(data_x[0]) == len(data_y) == len(data_m), (
            f"Expected same number of samples for TSplice {d} "
            f"X, Y and metadata, "
            f"but got\nX = {len(data_x[0])}\n"
            f"Y = {len(data_y)}\nmetadata = {len(data_m)}"
        )
        if save_tsplice_data:
            path_x = os.path.join(tsplice_data_dir, out_key_x + ".p")
            path_y = os.path.join(tsplice_data_dir, out_key_y + ".p")
            path_m = os.path.join(tsplice_data_dir, out_key_m + ".csv")
            save_pickle(
                data=[
                    tsplice_one_hots[f"{d}_{seq}"]
                    for seq in tsplice_seqs
                ] + tsplice_cell_mean,
                path=path_x
            )
            save_pickle(
                data=y_tsplice[f"{d}_y"],
                path=path_y
            )
            data_m.to_csv(path_m, index=False)
            print(f"Saved: {path_x}\n{path_y}\n{path_m}")
        tsplice_data[out_key_x] = data_x
        tsplice_data[out_key_y] = data_y
        tsplice_data[out_key_m] = data_m

    print("got final tsplice data")

    
    if debug:
        breakpoint()
        print("making MTSplice split")

    train_var_ids = metadata["metadata_train"]["var_id"].tolist()
    val_var_ids = metadata["metadata_val"]["var_id"].tolist()
    test_var_ids = metadata["metadata_test"]["var_id"].tolist()

    # Repeat for MTSplice split
    # here, just do the same splits as MMSplice and include the seqL, seqR 
    # and have {cell}_dlogit as the output variable

    merged_df = merged_df.apply(prepare_mmsplice_seqs, axis=1)
    merged_df = merged_df.apply(prepare_tsplice_seqs, axis=1)
    merged_df = merged_df.apply(prepare_tsplice_ref_seqs, axis=1)
    print("prepared seqs")

    train_split_mm = merged_df[merged_df.var_id.isin(train_var_ids)].copy()
    val_split_mm = merged_df[merged_df.var_id.isin(val_var_ids)].copy()
    test_split_mm = merged_df[merged_df.var_id.isin(test_var_ids)].copy()


    # Remove NaNs at the delta logit scale
    # this ensures we don't have NaNs with any scaling
    val_split_mm = remove_split_nans(
        val_split_mm,
        cell_types,
        suffix="_dlogit"
    )
    test_split_mm = remove_split_nans(
        test_split_mm,
        cell_types,
        suffix="_dlogit"
    )

    print("got mmsplice splits")

    mmsplice_seqs = [
        "acceptor_intron",
        "acceptor", 
        "exon",
        "donor",
        "donor_intron"
    ] 
    mmsplice_ref_seqs = [i + "_ref" for i in mmsplice_seqs]

    if debug:
        breakpoint()
        " check made seqs "

    mt_seqs = {
        "train" : {},
        "val" : {},
        "test" : {}
    }
    mtsplice_seqs = (
        mmsplice_ref_seqs
        + mmsplice_seqs
        + tsplice_ref_seqs
        + tsplice_seqs
    )
    for i in mtsplice_seqs:
        mt_seqs["train"][i] = train_split_mm[i].tolist()
        mt_seqs["val"][i] = val_split_mm[i].tolist()
        mt_seqs["test"][i] = test_split_mm[i].tolist()

    ref_psi_keys = [
        i for i in train_split_mm
        if "pooled_psi_clipped" in i
        and "_ref" in i
    ]
    metadata_mt = {}
    metadata_mt["metadata_train"] = make_metadata(
        train_split_mm, 
        metadata,
        ref_psi_keys
    )
    metadata_mt["metadata_val"] = make_metadata(
        val_split_mm,
        metadata,
        ref_psi_keys
    )
    metadata_mt["metadata_test"] = make_metadata(
        test_split_mm,
        metadata,
        ref_psi_keys
    )
    mtsplice_one_hots = one_hot_encode_all_mt(
        train=mt_seqs["train"],
        val=mt_seqs["val"],
        test=mt_seqs["test"],
        split_ref_and_var=False
    )
    y_mtsplice = {}
    # mtsplice target variable is the variant logit
    # according ot the MTSplice paper
    y_mtsplice["train_y"] = train_split_mm[[
        f"{cell}_pooled_logit"
        for cell in cell_types
    ]].to_numpy()
    y_mtsplice["val_y"] = val_split_mm[[
        f"{cell}_pooled_logit"
        for cell in cell_types
    ]].to_numpy()
    y_mtsplice["test_y"] = test_split_mm[[
        f"{cell}_pooled_logit"
        for cell in cell_types
    ]].to_numpy()
    ref_cell_psi = [f"{cell}_pooled_psi_clipped_ref" for cell in cell_types]
    train_split_mm["logit_mean_ref"] = (
        train_split_mm[ref_cell_psi]
        .mean(axis=1)
        .apply(logit)
    )
    val_split_mm["logit_mean_ref"] = (
        val_split_mm[ref_cell_psi]
        .mean(axis=1)
        .apply(logit)
    )
    test_split_mm["logit_mean_ref"] = (
        test_split_mm[ref_cell_psi]
        .mean(axis=1)
        .apply(logit)
    )
    ref_psi = {
        "train" : train_split_mm[ref_cell_psi].to_numpy(),
         "val" : val_split_mm[ref_cell_psi].to_numpy(),
         "test" : test_split_mm[ref_cell_psi].to_numpy(),
    }
    mtsplice_cell_means = {}
    mtsplice_cell_means["train"] = train_split_mm["logit_mean_ref"].to_numpy()
    mtsplice_cell_means["train"] = np.reshape(
        mtsplice_cell_means["train"],
        (len(mtsplice_cell_means["train"]), 1)
    )
    mtsplice_cell_means["val"] = val_split_mm["logit_mean_ref"].to_numpy()
    mtsplice_cell_means["val"] = np.reshape(
        mtsplice_cell_means["val"],
        (len(mtsplice_cell_means["val"]), 1)
    ) 
    mtsplice_cell_means["test"] = test_split_mm["logit_mean_ref"].to_numpy()
    mtsplice_cell_means["test"] = np.reshape(
        mtsplice_cell_means["test"],
        (len(mtsplice_cell_means["test"]), 1)
    ) 
    mtsplice_data_dir = mtsplice_output_dir
    if not os.path.exists(mtsplice_data_dir):
        print(f"creating mtsplice_data_dir (mtsplice_data_dir)")
        os.mkdir(mtsplice_data_dir)
    mtsplice_data = {}
    for d in ("train", "val", "test"):
        mtsplice_cell_mean = [mtsplice_cell_means[d]]
        out_key_x = f"x_{d}"
        out_key_y = f"y_{d}"
        out_key_m = f"metadata_{d}"
        out_key_psi = f"psi_{d}"
        data_x = [
            mtsplice_one_hots[f"{d}_{seq}"]
            for seq in mtsplice_seqs
        ] + mtsplice_cell_mean
        data_y = y_mtsplice[f"{d}_y"]
        data_m = metadata_mt[out_key_m]
        assert len(data_x[0]) == len(data_y) == len(data_m), (
            "Expected same number of samples for MTSplice X, Y and metadata, "
            f"but got\nX = {len(data_x[0])}\n"
            f"Y = {len(data_y)}\nmetadata = {len(data_m)}"
        )
        if save_mtsplice_data:
            path_x = os.path.join(mtsplice_data_dir, out_key_x + ".p")
            path_y = os.path.join(mtsplice_data_dir, out_key_y + ".p")
            path_m = os.path.join(mtsplice_data_dir, out_key_m + ".csv")
            path_psi = os.path.join(mtsplice_data_dir, out_key_psi + ".p")
            try:
                save_pickle(
                    data=data_x,
                    path=path_x,
                )
            except FileNotFoundError as e:
                print("DATA PATH X", path_x)
                print("CURR DIRECTORY", os.get_cwd())
                path_test = path_x.split("/")
                path_curr = path_test[0]
                for i in path_test:
                    print(path_curr, os.path.exists(path_curr))
                    path_curr = os.path.join(path_curr, i)
                raise e
            save_pickle(
                data=data_y,
                path=path_y,
            )
            save_pickle(
                data=ref_psi[d],
                path=path_psi,
            )
            metadata_mt["metadata_" + d].to_csv(path_m, index=False)
            print(f"Saved: {path_x}\n{path_y}\n{path_m}\n{path_psi}")
        mtsplice_data[out_key_x] = data_x
        mtsplice_data[out_key_y] = data_y
        mtsplice_data[out_key_m] = data_m
        mtsplice_data[out_key_psi] = ref_psi[d]

    print("got final mtsplice data")
    
    if save_mtsplice_data:
        mtsplice_distribution_plot(
            train=y_mtsplice["train_y"],
            val=y_mtsplice["val_y"],
            test=y_mtsplice["test_y"],
            data_dir=mtsplice_data_dir,
            scale="Variant Logit"
        )

    if debug:
        breakpoint()
        " final "
    return tsplice_data, mtsplice_data


def save_opts(opts):
    if "--debug" in opts:
        return
    import json
    d1 = opts["--tsplice_output_dir"]
    d1 = os.path.join(d1, "run_metadata.json")
    d2 = opts["--mtsplice_output_dir"]
    d2 = os.path.join(d2, "run_metadata.json")
    try:
        with open(d1, "w") as f:
            json.dump(opts, f)
    except Exception as e:
        print(f"could not save opts as json to {d1}:\n{e}")
    try:
        with open(d2, "w") as f:
            json.dump(opts, f)
    except Exception as e:
        print(f"could not save opts as json to {d2}:\n{e}")
    return
     


help_="""
New tsplice data pipeline:

read merged df
read metadata
make split df
set up dictionaries for get_tsplice_df
get tsplice_df using get_tsplice_splits_metadata
check if any NEW families added
get one hots (modify get_sequences...)
use MMSplice split for MTSplice split
but use Y values for cell specific stuff
and new sequences
"""


if __name__ == "__main__":
    print("testing data pipeline")
    opts, args = getopt.getopt(sys.argv[1:],"", [
        "merged_data_path=",
        "all_samples_path=",
        "mmsplice_data_dir=",
        "tsplice_output_dir=",
        "mtsplice_output_dir=",
        "slurm_job_id=",
        "debug",
        "help",
    ])
    opts = dict(opts)
    if "--help" in opts:
        print(help_)
        sys.exit(0)

    if "--debug" in opts:
        project_root = os.path.join(
            "/storage",
            "yu",
            "Projects",
            "P000--ESL_continuation",
            "GitHub",
            "P000--Exon_Skipping_Library",
        )
        data_dir = os.path.join(
            project_root,
            "..",
            "..",
            "Figures_SK",
            "General_preprocessing",
            "output_5_23_2026"
        )
        merged_data_path = os.path.join(
            data_dir,
            "merged_05_23_2026.csv"
        )
        all_samples_path = os.path.join(
            data_dir, 
            "05_23_20261_e-2_ALL_WTS_VARS_NO_DELTAS_with_SI.csv"
        )
        mmsplice_data_dir = os.path.join(
            project_root,
            "models",
            "data",
            "mmsplice14"
        )
        tsplice_output_dir = os.path.join(
            project_root, 
            "models",
            "data",
            "merged_mm_mt_splice_logit_tsplice_split2",
        )
        mtsplice_output_dir = os.path.join(
            project_root, 
            "models",
            "data",
            "merged_mm_mt_splice_logit_mtsplice_split2",
        )
        debug = True
    else:
        merged_data_path = opts["--merged_data_path"]
        all_samples_path = opts["--all_samples_path"]
        mmsplice_data_dir = opts["--mmsplice_data_dir"]
        tsplice_output_dir = opts["--tsplice_output_dir"]
        mtsplice_output_dir = opts["--mtsplice_output_dir"]
        slurm_job_id = opts.get("--slurm_job_id", None)
        debug = False

    print(opts)

    tsplice_data, mtsplice_data = tsplice_data_pipeline3(
        merged_data_path,
        all_samples_path,
        mmsplice_data_dir,
        tsplice_output_dir,
        mtsplice_output_dir,   
        save_tsplice_data=not debug,
        save_mtsplice_data=not debug,
        debug=debug,
    )
    save_opts(opts)
    print("done")

