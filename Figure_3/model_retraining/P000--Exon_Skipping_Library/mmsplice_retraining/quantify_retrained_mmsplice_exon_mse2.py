import os
import pickle
import getopt
import sys
import json
from collections import defaultdict

if __name__ == "__main__":
    mmsplice_retraining = os.path.dirname(__file__)
    project = os.path.dirname(mmsplice_retraining)
    if project not in sys.path:
        sys.path.append(project)

import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import scipy.stats as stats
from src.load_data import load_splits_dir
from src.utils.parsing import ErrorWrapper, bool_map
from OSU import create_directory


fig_exons = {
"fig3_d":set([
"MYH11 exon 42"
]),

"fig3_e":set([
"LMNA exon 10"
]),

"fig3_f":set([
"SCN5A exon 24",
]),

"fig3_h":set([
"ADA exon 7",
"AFF2 exon 5",
"AKAP9 exon 4",
"AMPD1 exon 2",
"ANK2 exon 36",
"ANK3 exon 23",
"CACNA1C exon 10",
"CACNA1C exon 21",
"CACNA1C exon 30",
"CACNA1C exon 31",
"CASK exon 19",
"DEPDC5 exon 33",
"DEPDC5 exon 6",
"DMD exon 71",
"DRD2 exon 6",
"GNAS exon 3",
"KCNQ2 exon 9",
"MAPT exon 9",
"MEF2C exon 5",
"MEF2C exon 8",
"NF1 exon 31",
"NRXN1 exon 3",
"NRXN1 exon 8",
"PAX5 exon 9",
"PAX6 exon 6",
"PCCA exon 2",
"PCCB exon 3",
"PCCB exon 4",
"SYNGAP1 exon 14",
"TSC2 exon 32",
"TTN exon 224",
]),

"fig4_b":set([
"BIN1 exon 16",
]),

"fig5_c_high_cluster_79":set([
"TIMM44 exon 11",
"CLN3 exon 5",
"DEPDC5 exon 33",
]),

"fig5c_low_cluster_79":set([
"IMPDH1 exon 4",
"COL11A2 exon 6",
"MEF2C exon 5",
"GPI exon 5",
"IL2RA exon 5",
"IVD exon 2",
"HMBS exon 2",
"ELN exon 24",
"NDUFAF5 exon 9",
]),

"fig5c_low_cluster_23":set([
"NPC2 exon 4",
"ASAH1 exon 4",
"DYSF exon 17",
"BCKDHA exon 3",
"BIN1 exon 16",
]),

"fig5d_high_cluser_50":set([
"CFTR exon 5",
"ACADVL exon 3",
"COL11A2 exon 6",
"GFM2 exon 2",
]),

"fig5d_high_cluster_54":set([
"NDUFAF5 exon 9",
"ERCC2 exon 3",
"HMBS exon 6",
"MYBPC1 exon 4",
"COL11A2 exon 7",
"SHOX2 exon 2",
"NEK1 exon 20",
"MUTYH exon 6",
]),

"fig_5d_low_cluster_54" : set([
"L1CAM exon 3",
"MEF2C exon 5",
"HMBS exon 10",
]),

"fig_5d_low_cluster_23" : set([
"NPC2 exon 4",
"DYSF exon 17",
"ASAH1 exon 4",
"BCKDHA exon 3",
"BIN1 exon 16",
]),

"fig_5d_lo2_cluster_61" : set([
"ECEL1 exon 15",
"GH1 exon 3",
"SNCA exon 3",
"DRD2 exon 6",
"ADA exon 7",
"GCDH exon 5",
"TNNT2 exon 5",
]),

"fig_5e_high_cluster_26" : set([
"NEK1 exon 20",
"SCN5A exon 24",
"TNNT2 exon 5",
]),

"fig_5e_low_cluster_26": set([
"ART4 exon 2",
"TTC8 exon 7",
]),

"fig_5e_high_cluster_143" : set([
"SLC26A5 exon 12",
"CACNA2D4 exon 28",
"IMPDH1 exon 7",
"SCN5A exon 24",
"MEFV exon 8",
"MYBPC1 exon 4",
"COLQ exon 5",
"RYR1 exon 94",
"MFAP5 exon 3",
"DEPDC5 exon 33",
"CACNA1C exon 30",
"ECEL1 exon 15",
"COL11A2 exon 7",
]),

"fig_5e_low_cluster_75" : set([
"PAX6 exon 6",
"CHRND exon 3",
"SOS1 exon 21",
]),

"fig5e_low_cluster_118" : set([
"SCN5A exon 24",
"ASAH1 exon 4",
"TIMM44 exon 11",
]),

"fig6b": set([
"MEF2C exon 8",
]),

"fig6c": set([
"MEF2C exon 8",
]),

"fig6d": set([
"DIAPH1 exon 2",
"USP28 exon 6",
"TNNT2 exon 5",
"OCA2 exon 10",
]),

"fig6f": set([
"DMD exon 71",
]),

"fig6h": set([
"UROS exon 3",
"ABCB7 exon 2",
]),
}


def get_aggregate_data(x_train, x_val, x_test):
    x_full = [None] * len(x_train)
    for i in range(len(x_train)):
        x_full[i] = np.concatenate(
            [x_train[i], x_val[i], x_test[i]],
            axis=0
        )
    return x_full


def quantify_predictions_mse(predictions, baseline, true, threshold):
    """
    quantify exons that have better performance
    above a threshold (%)
    """
    baseline_mse = (baseline - true)**2
    predictions_mse = (predictions - true)**2
    percent_change_error = predictions_mse / baseline_mse
    print(
        f"Number of predictions with MSE less than "
        f"{threshold * 100}% of baseline:",
        np.sum(percent_change_error < threshold)
    )
    print(
        f"{'Percentage of these predictions out of the total:'.ljust(59)} "
        f"{100*np.sum(percent_change_error < threshold)/len(true)}%"
        )
    return
        

def write_ref_nums_to_file(path, data):
    train_df = {}
    val_df = {}
    test_df = {}
    for k in data:
        if "train" in k:
            train_df[(k.split("train")[1])] = data[k]
        elif "val" in k:
            val_df[(k.split("val")[1])] = data[k]
        elif "test" in k:
            test_df[(k.split("test")[1])] = data[k]
        else:
            raise KeyError("Unrecognized dataset:" + k)
    train_df = pd.DataFrame(train_df)
    val_df = pd.DataFrame(val_df)
    test_df = pd.DataFrame(test_df)
    train_df.to_csv(os.path.join(path, "train_refs.csv"), index=False)
    val_df.to_csv(os.path.join(path, "val_refs.csv"), index=False)
    test_df.to_csv(os.path.join(path, "test_refs.csv"), index=False)
    return 


def filter_magnitude(true, threshold):
    """
    filter for predictions with some 
    dlogit variant effect,
    agreeing with the true values
    """
    significant = np.abs(true) > threshold
    # significant = significant * (np.abs(predictions) > threshold)
    insig = np.logical_not(significant)
    return significant, insig


def filter_magnitude_and_predictions(predicted, true, threshold):
    """
    filter for predictions with some 
    dlogit variant effect,
    agreeing with the true values
    """
    significant = np.abs(true) > threshold
    predicted_significant = np.abs(predicted) > threshold
    predicted_insignificant = np.abs(predicted) <= threshold
    # significant = significant * (np.abs(predictions) > threshold)
    insig = np.logical_not(significant)
    return significant, insig, predicted_significant, predicted_insignificant


def quantify_predictions_mse_thresholded(
        retrained,
        baseline,
        true,
        thresholds,
        err_func="MSE"
    ):
    """
    Gets improvements by MSE
    """
    if err_func == "MSE":
        baseline_err = (baseline - true) ** 2
        retrained_err = (retrained - true) ** 2
    elif err_func == "MAE":
        baseline_err = np.abs(baseline - true)
        retrained_err = np.abs(retrained - true)


    retrained_better = retrained_err < baseline_err
    baseline_better = baseline_err < retrained_err

    out_tsv = {
        "baseline":np.squeeze(baseline), 
        "true":np.squeeze(true),
        "retrained":np.squeeze(retrained),
        "retrained_better_all":np.squeeze(retrained_better),
        "baseline_better_all":np.squeeze(baseline_better),
    }
    for t in thresholds:
        try:
            retrained_better_t = np.logical_and(retrained_better, true > t)
        except TypeError as e:
            print(e)
            breakpoint()
        baseline_better_t = np.logical_and(baseline_better, true > t)
        out_tsv[f"retrained_better_{t}"] = retrained_better_t
        out_tsv[f"baseline_better_{t}"] = baseline_better_t
    return out_tsv


def quantify_predictions_direction(predictions, baseline, true, threshold):
    baseline_correct = (baseline < 0) * (true < 0) + (baseline > 0) * (true > 0) + (baseline == 0) * (true == 0)
    predictions_correct = (predictions < 0) * (true < 0) + (predictions > 0) * (true > 0) + (predictions == 0) * (true == 0)
    N = len(true)
    predictions_correct = np.logical_and(predictions_correct, filter_magnitude(true, threshold)[0])
    baseline_correct = np.logical_and(baseline_correct, filter_magnitude(true, threshold)[0])
    num_baseline_correct = np.sum(baseline_correct)
    num_predictions_correct = np.sum(predictions_correct)
    percent_baseline_correct = round(100 * (num_baseline_correct / N), 4)
    percent_predictions_correct = round(100 * (num_predictions_correct / N), 4)
    print(f"Threshold ∆logit = {threshold}")
    print(f"number of correct directions (baseline): {num_baseline_correct} ({percent_baseline_correct})%")
    print(f"number of correct directions (retrained): {num_predictions_correct} ({percent_predictions_correct})%")
    corrected = np.logical_and(predictions_correct, np.logical_not(baseline_correct))
    worse = np.logical_and(baseline_correct, np.logical_not(predictions_correct))
    num_worse = np.sum(worse)
    percent_worse = round(100 * num_worse / N, 4)
    same = np.logical_not(np.logical_xor(predictions_correct, baseline_correct))
    num_same = np.sum(same)
    percent_same = round(100 * num_same / N, 4)
    num_corrected = np.sum(corrected)
    percent_corrected = round(100 * num_corrected / N, 4)
    print(f"number corrected (wrong in baseline, correct retrained): {num_corrected} ({percent_corrected})%")
    print(f"number worse (wrong in retrained, correct baseline): {num_worse} ({percent_worse})%")
    print(f"number same (either correct or wrong in both): {num_same} ({percent_same})%")
    return corrected, worse, same


def map_variants_info(merged_psi, ref_nums):
    ref_info = {}
    for i in range(len(merged_psi)):
        row = merged_psi.iloc[i]
        ref = int(row["ref_id"])
        ref_info[ref] = {}

        ref_info[ref]["gene_exon"]  = row["gene_exon"]
        ref_info[ref]["snp"] = row["snp"]
        ref_info[ref]["event_id"] = row["event_id"]
    return ref_info


def search_gene_exon(gene_exon):
    """
    annotates exon if it is part of 
    a figure in the paper
    """
    hits = set()
    for fig in fig_exons:
        if gene_exon in fig_exons[fig]:
            hits.add(fig)
    return hits


def get_loaded_pickle(data_dir, point_file = "x_train.p", extension=None):
    """
    Helper function to load saved data.
    loads in every file from a directory,
    unless the specific extension is specified.

    Checks if path exists, and keeps track
    of wether the reading was successful
    """
    dict_ = {}
    if not os.path.exists(os.path.join(data_dir, point_file)):
        print(os.path.join(data_dir, point_file))
        return False, {}
    else:
        for name in os.listdir(data_dir):
            if extension is not None and name.split(".")[-1] != extension:
                continue
            path = os.path.join(data_dir, name)
            if os.path.exists(path):
                with open(path, "rb") as f:
                    dict_[name.split(".")[0]] = pickle.load(f)
            else:
                print("path", path, "does not exist")
    return True, dict_


def is_double(x):
    return ";" in x["snp"]


help_="""
Script to quantify which exons
have better predictions with the 
retrained MMSplice model in the 
held-out dataset

'Better' is defined as having 
an improved MSE (or MAE) with the true
delta logit (variant logit - ref logit) 

"""
inputs_ = [
    "mmsplice_splits_dir=",
    "mmsplice_predictions_path=",
    "output_dir=",
    "thresholds=",
    "split=",
    "drop_double_vars=",
    "err=",
    "debug",
    "help",
]
if __name__ == "__main__":
    opts, args = getopt.getopt(sys.argv[1:],"", inputs_)
    opts = dict(opts)

    if "--help" in opts:
        print(help_)
        sys.exit(0)

    if "--debug" in opts:
        mmsplice_splits_dir = os.path.join(
            project,
            "models",
            "data",
            "mmsplice14"
        )
        mmsplice_predictions_path = os.path.join(
            project,
            "models",
            "mmsplice_revised",
            "mmsplice139",
            "predictions.csv"
        )
        output_dir = "/storage/yu/Projects/P000--ESL_continuation/Analysis/quantify_exons_DEBUG"
        thresholds = [0.2, 1.0]
        split = "Val"
        drop_double_vars = False
        err = "MSE"
        debug = True
    else:
        opts = ErrorWrapper(opts, max_printout_size=300) 
        mmsplice_predictions_path = opts["--mmsplice_predictions_path"]
        mmsplice_splits_dir = opts["--mmsplice_splits_dir"]
        output_dir = opts.get("--output_dir", "")
        thresholds = opts["--thresholds"].split(",")
        split = opts["--split"]
        drop_double_vars = bool_map(opts["--drop_double_vars"])
        err = opts["--err"]
        debug = False
        opts.check_inputs()


    print(opts, flush=True)

    thresholds = [float(i) for i in thresholds if isinstance(i, str)]
    create_directory(output_dir)

    metadata_path = os.path.join(mmsplice_splits_dir, "run_metadata.json")
    with open(metadata_path, 'r', encoding='utf-8') as f:
        data_info = json.load(f)

    merged_df_path = data_info["merged_df_path"]
    merged_df = pd.read_csv(merged_df_path)


    predictions = pd.read_csv(mmsplice_predictions_path)
    if split.lower() != "full":
        test_set = predictions[predictions["Split"] == split]
    else:
        test_set = predictions

    _, metadata = load_splits_dir(mmsplice_splits_dir, extension=".csv")
    try:
        metadata_test = metadata["metadata_" + split.lower()]
    except KeyError as e:
        if split == "full":
            metadata_test = pd.concat([
                metadata["metadata_train"],
                metadata["metadata_val"],
                metadata["metadata_test"]
            ], ignore_index=True)
        else:
            raise FileNotFoundError(f"Metadata does not exist for split '{split}'")

    if drop_double_vars:
        is_double_vec = metadata_test.apply(is_double, axis=1)
        is_single_vec = np.logical_not(is_double_vec)
        print("metadata len before filter:", len(metadata_test))
        print("test_set len before filter:", len(test_set))
        
        metadata_test = metadata_test[is_single_vec]
        test_set = test_set.reset_index()[is_single_vec]
            
        print("metadata len after filter:", len(metadata_test))
        print("test_set len after filter:", len(test_set))
        assert (metadata_test["var_id"].values == test_set["Variant_ID"].values).mean() == 1.0

    test_predictions = test_set["Retrained_MMSplice_Predicted_Delta_Logit"]
    y_test_logit_baseline = test_set["Baseline_MMSplice_Predicted_Delta_Logit"]
    y_test_logit_mmsplice = test_set["True_Delta_Logit"]


    baseline_r_value = stats.linregress(
        y_test_logit_baseline,
        y_test_logit_mmsplice
    ).rvalue

    retrained_r_value = stats.linregress(
        test_predictions,
        y_test_logit_mmsplice
    ).rvalue

    baseline_mse = np.mean(
        (y_test_logit_baseline - y_test_logit_mmsplice)**2
    ) 
    retrained_mse = np.mean(
        (test_predictions - y_test_logit_mmsplice)**2
    ) 
    
    print(
    f"""
Baseline {split} R:    {baseline_r_value}
Retrained {split} R:   {retrained_r_value}

Baseline {split} MSE:  {baseline_mse}
Retrained {split} MSE: {retrained_mse}
    """
    )

    corrected = {}
    worse = {}
    same = {}

    test_ref_ids = metadata_test["ref_id"].astype(int).tolist()
    test_event_ids = metadata_test["event_id"].tolist()

    plot_metadata = { "refs"       : test_ref_ids,
                      "event_ids"  : test_event_ids,}


    plot_title = f"MMSplice {split.title()} Set Direction Concordance with Thresholded Values"

    out_tsv = quantify_predictions_mse_thresholded(
        test_predictions,
        y_test_logit_baseline,
        y_test_logit_mmsplice,
        thresholds,
        err_func=err,
    )

    improved_exons_tsv = {
        "variant_id":[],
        "event_id":[],
        "snp":[],
        "gene_exon":[],
        "figure":[],
    }


    for threshold in thresholds:
        corrected[threshold] = out_tsv[f"retrained_better_{threshold}"].tolist()
        worse[threshold] = out_tsv[f"baseline_better_{threshold}"].tolist()
        same[threshold] = np.logical_not(np.logical_xor(corrected[threshold], worse[threshold]))

    eid_col = "event_id_161" if "event_id_161" in metadata_test else "event_id"
    percent_by_exon = {}
    gene_exon_to_eid = defaultdict(set)
    total_variants_by_exon = {}
    metadata_improved = defaultdict(list)
    for i, row in metadata_test.iterrows():
        event_id = row[eid_col]
        snp = row["snp"]
        gene_exon = row["gene_exon"]
        var_id = row["var_id"]
        gene_exon_to_eid[gene_exon].add(event_id)

        if gene_exon in total_variants_by_exon:
            total_variants_by_exon[gene_exon] += 1
        else:
            total_variants_by_exon[gene_exon] = 1
            percent_by_exon[gene_exon] = {}
            for threshold in thresholds:
                percent_by_exon[gene_exon][threshold] = {"corrected":0, "worse":0, "same":0}
        for threshold in thresholds:
            if corrected[threshold][i]:
                percent_by_exon[gene_exon][threshold]["corrected"] += 1
                metadata_improved[f"threshold_{threshold}_status"].append("corrected")
            elif worse[threshold][i]:
                percent_by_exon[gene_exon][threshold]["worse"] += 1
                metadata_improved[f"threshold_{threshold}_status"].append("worse")
            else:
                percent_by_exon[gene_exon][threshold]["same"] += 1
                metadata_improved[f"threshold_{threshold}_status"].append("same")
    
    for i in metadata_improved:
        metadata_test[i] = metadata_improved[i]

    for i in test_set:
        if i not in metadata_test:
            metadata_test[i] = test_set.reset_index()[i]

    
    output_path = os.path.join(
            output_dir,
            f"all_{err.lower()}_improvements_{split.lower()}.tsv"
    )
    metadata_test.to_csv(
        output_path,
        sep='\t',
        index=False
    )
    print(
        "saved metadata + improved + predictions:",
        output_path,
    )

    improved_exons_tsv = defaultdict(list)
    # print("\nNumber of corrected variants by exon (test dataset)")
    for exon in percent_by_exon:
        improved_exons_tsv["gene_exon"].append(exon)
        improved_exons_tsv["num_variants"].append(total_variants_by_exon[exon])
        for threshold in thresholds:
            corrected_ = percent_by_exon[exon][threshold]["corrected"]
            worse_ = percent_by_exon[exon][threshold]["worse"]
            same_ = percent_by_exon[exon][threshold]["same"]
            total_ = corrected_ + worse_ + same_
            improved_exons_tsv[f"corrected_threshold_{threshold}"].append(corrected_)
            improved_exons_tsv[f"worse_threshold_{threshold}"].append(worse_)
            improved_exons_tsv[f"same_threshold_{threshold}"].append(same_)

            improved_exons_tsv[f"%corrected_threshold_{threshold}"].append(
                np.round(100 * corrected_ / total_, 3)
            )
            improved_exons_tsv[f"%worse_threshold_{threshold}"].append(
                np.round(100 * worse_ / total_, 3)
            )
            improved_exons_tsv[f"%same_threshold_{threshold}"].append(
                np.round(100 * same_ / total_, 3)
            )

        improved_exons_tsv[eid_col].append(",".join(list(gene_exon_to_eid[exon])))

        hits = search_gene_exon(exon)
        improved_exons_tsv["figure"].append(",".join(list(hits)))

        # print(f"{exon} ({total_variants_by_exon[exon]} total variants):")
        for threshold in percent_by_exon[exon]:
            line = f"threshold {threshold}: "
            for result in percent_by_exon[exon][threshold]:
                n = percent_by_exon[exon][threshold][result]
                percent = np.round(100 * n / total_variants_by_exon[exon], 3)
                line += f"{n} {result} ({percent}%) ".ljust(20)
            # print(line)
 


    improved_exons_tsv = pd.DataFrame(improved_exons_tsv)
    output_path = os.path.join(
        output_dir,
        f"exon_specific_{err.lower()}_improvements_{split.lower()}.tsv"
    )
    improved_exons_tsv.to_csv(
        output_path,
        sep='\t',
        index=False
    )
    print("saved per exon", output_path)
    print("done")
             


