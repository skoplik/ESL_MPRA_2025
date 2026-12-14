import os
import getopt
import sys
import numpy as np
import pandas as pd
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def save_filter(filter_, filter_file):
    df = pd.DataFrame({
      "var_id" : [i for i in filter_]
    })
    df.to_csv(filter_file, index = False)
    return 


help_="""
Script to make filer helper files
for use in figure 3 code.
"""
inputs = [
    "merged_df_path=",
    "all_samples_path=",
    "mmsplice_predictions_path=",
    "mtsplice_predictions_path=",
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
        merged_df_path = "/storage/yu/Projects/P000--ESL_continuation/Figures_SK/General_preprocessing/output_5_23_2026/merged_05_23_2026.csv"
        all_samples_path = "/storage/yu/Projects/P000--ESL_continuation/Figures_SK/General_preprocessing/output_5_23_2026/05_23_2026_1e-2_ALL_WITH_WT_with_SI.csv"
        mmsplice_predictions_path = "/storage/yu/Projects/P000--ESL_continuation/GitHub/P000--Exon_Skipping_Library/models/mmsplice_revised/mmsplice139/predictions.csv" 
        mtsplice_predictions_path = "/storage/yu/Projects/P000--ESL_continuation/GitHub/P000--Exon_Skipping_Library/models/mtsplice_revised/mtsplice_ensemble14/predictions/mtsplice_predictions_dlogit.csv" 
        output_dir = "/storage/yu/Projects/P000--ESL_continuation/figure_tars/helper_files/filters"
    else:
        merged_df_path = opts["--merged_df_path"]
        all_samples_path = opts["--all_samples_path"]
        mmsplice_predictions_path = opts["--mmsplice_predictions_path"]
        mtsplice_predictions_path = opts["--mtsplice_predictions_path"]
        output_dir = opts["--output_dir"]
    

    merged_df = pd.read_csv(merged_df_path)
    all_samples = pd.read_csv(all_samples_path)
    mmsplice_predictions = pd.read_csv(mmsplice_predictions_path)
    mtsplice_predictions = pd.read_csv(mtsplice_predictions_path)
    
    full_to_eid = {}
    for i, row in all_samples.iterrows():
        snp = row["snp"]
        eid = row["event_id_161"]
        if snp == "none":
            full = row["full_seq"]
            if full in full_to_eid:
                eid2 = full_to_eid[full]
                assert eid2 == eid
            full_to_eid[full] = eid


    mmsplice_variants = set(mmsplice_predictions["Variant_ID"].tolist())
    mtsplice_variants = set(mtsplice_predictions["var_id"].tolist())

    WTPSI_COLS = [i for i in merged_df if "pooled_psi_raw_ref" in i]
    edge = merged_df[WTPSI_COLS].apply(lambda r: (r == 0).any() or (r == 1).any(), axis=1)
    non_edge = merged_df[~edge].copy()
    non_edge_variants = set(non_edge["var_id"].tolist())


    train_variants = set(
        mmsplice_predictions[
            mmsplice_predictions["Split"] == "Train"
        ]["Variant_ID"].tolist())
    val_variants = set(
        mmsplice_predictions[
            mmsplice_predictions["Split"] == "Val"
        ]["Variant_ID"].tolist())
    test_variants = set(
        mmsplice_predictions[
            mmsplice_predictions["Split"] == "Test"
        ]["Variant_ID"].tolist())

    train_variants_mt = set(
        mtsplice_predictions[
            mtsplice_predictions["split"] == "train"
        ]["var_id"].tolist())
    val_variants_mt = set(
        mtsplice_predictions[
            mtsplice_predictions["split"] == "val"
        ]["var_id"].tolist())
    test_variants_mt = set(
        mtsplice_predictions[
            mtsplice_predictions["split"] == "test"
        ]["var_id"].tolist())
    all_merged = set(merged_df["var_id"].tolist())


    filters = [
        all_merged,
        mmsplice_variants,
        mmsplice_variants & non_edge_variants,
        non_edge_variants,
        train_variants,
        val_variants,
        test_variants,
        test_variants & non_edge_variants,
        train_variants_mt,
        val_variants_mt,
        test_variants_mt,
    ]
    filter_names = [
        "All merged samples",
        "All MMSplice valid",
        "MMSplice valid 0-1 filter",
        "0-1 filter",
        "MMSplice train set",
        "MMSplice val set",
        "MMSplice test set",
        "MMSplice test, 0-1 filter",
        "MTSplice train set",
        "MTSplice val set",
        "MTSplice test set",
    ]
    for i, filter_ in enumerate(filters):
        filter_file = (filter_names[i]
            .replace(" ", "_")
            .replace("/", "_")
            .replace(",", "_")
            .lower()
        )
        while "__" in filter_file:
            filter_file = filter_file.replace("__", "_")
        save_filter(
            filter_=filter_,
            filter_file=os.path.join(
                output_dir,
                filter_file + ".csv"
            ),
        )

    logging.info("DONE")
