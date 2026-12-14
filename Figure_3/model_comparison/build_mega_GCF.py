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
import re


def rename_id_col(df, final_id):
    id_col = check_id_col(df)
    df = df.rename(
        columns={
            id_col : final_id
        },
    )
    return df


def check_id_col(df):
    if "Reference" in df:
        return "Reference"
    if "var_id" in df:
        return "var_id"
    if "Variant ID" in df:
        return "Variant ID"
    if "Variant_ID" in df:
        return "Variant_ID"
    raise ValueError("Dataframe does not have known variant ID column.")


def print_first_key(df_name, df):
    for i in df:
        print(df_name, i)
        return


def print_delta_logit_cols(df):
    for i in df:
        if i.endswith("delta_logit"):
            print(i)
    return


def read_prediction(path):
    if path.endswith(".tsv"):
        return pd.read_csv(path, sep="\t")
    elif path.endswith(".csv"):
        return pd.read_csv(path)
    else:
        file_name = os.path.split(path)[-1]
        raise ValueError(
            f"File extension for predictions ({file_name}) "
            f"must be .csv or .tsv"
        )


def read_split_file(path, num_files=None):
    """
    AlphaGenome files when predictions are done
    in parallel, combine batched dataframes into one.
    searches directory for files ending in _split_{i}.tsv,
    stopping when no others are found.
    """
    dir_, file_ = os.path.split(path)
    predictions_df = []
    i = 0
    while True:
        if num_files is not None and i > num_files - 1:
            break
        file_split = re.sub(
            r"_split_\d+\.tsv",
            f"_split_{i}.tsv",
            file_,
            count=0,
            flags=0
        )
        path = os.path.join(dir_, file_split)
        if not os.path.exists(path):
            if num_files is not None and i != num_files:
                print(i, num_files)
                raise FileNotFoundError(
                    f"expected {num_files} files but only found {i}."
                )
            break
        predictions_df.append(pd.read_csv(path, sep="\t"))
        i += 1
    if not predictions_df:
        raise FileNotFoundError(
            f"No prediction files found in '{path}'."
        )
    ag_predictions = pd.concat(predictions_df, ignore_index=True) 
    return ag_predictions
        

help_="""
Merges predictions from HAL and Pangolin
into unfiltered alphagenome + spliceai + mmsplice
into merged (ref_id, var_id) format.

(16kb alphagenome)
(1Mb alphagenome)
(SpliceAI)
(Baseline MMSplice)
(Retrained MMSplice)
"""
inputs = [
    "alphagenome_16kb_path=",
    "alphagenome_1Mb_path=",
    "spliceai_path=",
    "mmsplice_path=",
    "hal_data_path=",
    "pangolin_data_path=",
    "output_path=",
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
        esl_mpra = os.path.dirname(
            os.path.dirname(
                os.path.dirname(__file__))
        )
        alphagenome_16kb_path = os.path.join(
            esl_mpra, "Figure_3",
            "AlphaGenome", "alphagenome_16kb", "alphagenome_16kb",
            "alphagenome_esl_predictions_16kb_split_0.tsv"
        )
        alphagenome_1Mb_path = (
            alphagenome_16kb_path.replace("16kb", "1Mb")
        )
        spliceai_path = os.path.join(
            esl_mpra, "Figure_3",
            "SpliceAI", 
            "spliceai_predictions", "spliceai_predictions_compass.csv"
        )
        mmsplice_path = os.path.join(
            esl_mpra, "Figure_3",
            "MMSplice", "mmsplice_predictions", "mmsplice_predictions.csv"
        )
        hal_data_path = os.path.join(
            esl_mpra, "Figure_3",
            "HAL", "hal_delta_logit_main_all_junctions.csv"
        )
        pangolin_data_path = os.path.join(
            esl_mpra, "Figure_3",
            "Pangolin", "pangolin_delta_logit_main_all_junctions.csv"
        )
        output_path = os.path.join(
            esl_mpra, "Figure_3",
            "model_comparison",
            "model_predicitons_GCF.csv"
        )
    else:
        alphagenome_16kb_path = opts["--alphagenome_16kb_path"]
        alphagenome_1Mb_path = opts["--alphagenome_1Mb_path"]
        spliceai_path = opts["--spliceai_path"]
        mmsplice_path = opts["--mmsplice_path"]
        pangolin_data_path = opts["--pangolin_data_path"]
        hal_data_path = opts["--hal_data_path"]
        output_path = opts["--output_path"]
        print(opts, flush=True)

    if "split" in alphagenome_16kb_path:
        ag_16kb_predictions = read_split_file(alphagenome_16kb_path)
    else:
        ag_16kb_predictions = read_prediction(alphagenome_16kb_path)
    if "split" in alphagenome_1Mb_path:
        ag_1Mb_predictions = read_split_file(alphagenome_1Mb_path)
    else:
        ag_1Mb_predictions = read_prediction(alphagenome_1Mb_path)
    ag_16kb_predictions = ag_16kb_predictions.rename(
        columns={
            "alphagenome_dlogit": "alphagenome_16kb_dlogit"
        }
    )
    ag_1Mb_predictions = ag_1Mb_predictions.rename(
        columns={
            "alphagenome_dlogit": "alphagenome_1Mb_dlogit"
        }
    )
    spliceai_predictions = read_prediction(spliceai_path)
    spliceai_predictions = spliceai_predictions.rename(
        columns={
            "predicted_dlogit": "spliceai_dlogit"
        }
    )
    mmsplice_predictions = read_prediction(mmsplice_path)
    hal_data_predictions = read_prediction(hal_data_path)
    pangolin_data_predictions = read_prediction(pangolin_data_path)

    print("alphagenome (16kb) len".ljust(25), len(ag_16kb_predictions))
    print("alphagenome (1Mb) len".ljust(25), len(ag_1Mb_predictions))
    print("spliceai len".ljust(25), len(spliceai_predictions))
    print("mmsplice len".ljust(25), len(mmsplice_predictions))
    print("hal data len".ljust(25), len(hal_data_predictions))
    print("pangolin data len".ljust(25), len(pangolin_data_predictions))
    print_first_key("ag_16kb_predictions", ag_16kb_predictions)
    print_first_key("ag_1Mb_predictions", ag_1Mb_predictions)
    print_first_key("spliceai_predictions", spliceai_predictions)
    print_first_key("mmsplice_predictions", mmsplice_predictions)
    print_first_key("hal_data_predictions", hal_data_predictions)
    print_first_key("pangolin_data_predictions", pangolin_data_predictions)
        
    if len(ag_16kb_predictions) != len(
            set(
                ag_16kb_predictions[check_id_col(ag_16kb_predictions)].tolist()
            )):
        raise ValueError("Alphagenome doesn't have unique variants")
    id_col = check_id_col(ag_16kb_predictions)
    ag_1Mb_predictions = rename_id_col(ag_1Mb_predictions, id_col)
    spliceai_predictions = rename_id_col(spliceai_predictions, id_col)
    mmsplice_predictions = rename_id_col(mmsplice_predictions, id_col)
    hal_data_predictions = rename_id_col(hal_data_predictions, id_col)
    pangolin_data_predictions = rename_id_col(pangolin_data_predictions, id_col)

    if "var_id" not in hal_data_predictions:
        raise ValueError(f"HAL data ({hal_data_path}) requires column 'var_id'.")

    df_merged = (
        ag_16kb_predictions.set_index(
        check_id_col(ag_16kb_predictions))
        .combine_first(
            ag_1Mb_predictions.set_index(
                check_id_col(ag_1Mb_predictions)))
        .combine_first(
            spliceai_predictions.set_index(
                check_id_col(spliceai_predictions)))
        .combine_first(
            mmsplice_predictions.set_index(
                check_id_col(mmsplice_predictions)))
        .combine_first(
            hal_data_predictions.set_index(
                check_id_col(hal_data_predictions)))
        .combine_first(
            pangolin_data_predictions.set_index(
                check_id_col(pangolin_data_predictions)))
        .reset_index()
    )

    missing_keys = []
    try:
        df_merged["baseline_mmsplice_delta_logit"] = (
            df_merged["Baseline_MMSplice_Predicted_Delta_Logit"]
        )
    except KeyError as e:
        missing_keys.append("Baseline_MMSplice_Predicted_Delta_Logit")
        print(f"missing key {e}")
    try:
        df_merged["retrained_mmsplice_delta_logit"] = (
            df_merged["Retrained_MMSplice_Predicted_Delta_Logit"]
        )
    except KeyError as e:
        missing_keys.append("Retrained_MMSplice_Predicted_Delta_Logit")
        print(f"missing key {e}")
    try:
        df_merged["spliceai_delta_logit"] = (
            df_merged["spliceai_dlogit"]
        )
    except KeyError as e:
        missing_keys.append("spliceai_dlogit")
        print(f"missing key {e}")
    try:
        df_merged["alphagenome_delta_logit"] = (
            df_merged["alphagenome_16kb_dlogit"]
        )
    except KeyError as e:
        missing_keys.append("alphagenome_16kb_dlogit")
        print(f"missing key {e}")
    try:
        df_merged["alphagenome_16kb_delta_logit"] = (
            df_merged["alphagenome_16kb_dlogit"]
        )
    except KeyError as e:
        missing_keys.append("alphagenome_16kb_dlogit")
        print(f"missing key {e}")
    try:
        df_merged["alphagenome_1Mb_delta_logit"] = (
            df_merged["alphagenome_1Mb_dlogit"]
        )
    except KeyError as e:
        missing_keys.append("alphagenome_1Mb_dlogit")
        print(f"missing key {e}")

    if missing_keys:
        raise KeyError(repr(missing_keys))

    print_delta_logit_cols(df_merged)
    if not debug:
        df_merged.to_csv(output_path, index=False)
        print("SAVED TO:", output_path)
    else:
        breakpoint()
    
    logging.info("done")

