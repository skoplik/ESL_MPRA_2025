import os
import getopt
import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import logging
import subprocess
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# don't change this path, will import from model retraining
model_comparison = os.path.dirname(__file__)
figure3 = os.path.dirname(model_comparison)
model_retraining = os.path.join(figure3, "model_retraining")
project = os.path.join(model_retraining, "P000--Exon_Skipping_Library")
sys.path.append(project)

from mmsplice_retraining.mmsplice_model.mmsplice_build import (
    get_saved_model as get_saved_mmsplice,
)
from src.load_data import load_splits_dir


def add_predictions(
        predictions_df,
        retrained,
        baseline,
        y,
        metadata,
        split_name
    ):
    """
    Helper functions to build prediction dataframe.
    gathers IDs, predictions and true value into a
    single dataframe. split_name (Train, Val, Test)
    is used to identify which spits the predictions
    originated from.
    """
    var_ids = metadata["var_id"].tolist()
    ref_ids = metadata["ref_id"].tolist()
    intron1_sizes = metadata["intron1_len"].tolist()
    if "event_id_161" in metadata:
        event_ids = metadata["event_id_161"].tolist()
    else:
        event_ids = metadata["event_id"].tolist()
    dlogit_key = "MMSplice_Predicted_Delta_Logit"
    rt_dlogit_key = f"Retrained_{dlogit_key}"
    base_dlogit_key = f"Baseline_{dlogit_key}"
    for i in range(len(retrained)):
        predictions_df[rt_dlogit_key].append(retrained[i,0])
        predictions_df[base_dlogit_key].append(baseline[i,0])
        predictions_df["Variant_ID"].append(var_ids[i])
        predictions_df["Reference_ID"].append(ref_ids[i])
        predictions_df["Intron1 Size"].append(intron1_sizes[i])
        predictions_df["Event ID"].append(event_ids[i])
        predictions_df["True_Delta_Logit"].append(y[i,0])
        predictions_df["Split"].append(split_name)
    return predictions_df


help_="""
Script to remake predictions csv
"""
inputs = [
    "mmsplice_rt_weights_path=",
    "mmsplice_baseline_dir=",
    "data_dir=",
    "output_dir=",
    "debug",
    "help",
]
if __name__ == "__main__":
    opts, args = getopt.getopt(sys.argv[1:], "", inputs)
    opts = dict(opts)
    if "--help" in opts:
        print(help_)
        sys.exit(0)
    debug = "--debug" in opts
    if debug:
        mmsplice_rt_weights_path = "/storage/yu/Projects/P000--ESL_continuation/GitHub/P000--Exon_Skipping_Library/models/mmsplice_revised/mmsplice139/MMSplice_delta_logit_PSI_model_retrained_revised139.keras"
        mmsplice_baseline_dir = None
        data_dir = "/storage/yu/Projects/P000--ESL_continuation/GitHub/P000--Exon_Skipping_Library/models/data/mmsplice14"
        output_dir = "/storage/yu/Projects/P000--ESL_continuation/Analysis/model_comparison/DEBUG"
        splits = ("val",)
    else:
        mmsplice_rt_weights_path = opts["--mmsplice_rt_weights_path"]
        data_dir = opts["--data_dir"]
        output_dir = opts["--output_dir"]
        mmsplice_baseline_dir = opts["--mmsplice_baseline_dir"]
        splits = ("train", "val", "test")

    loaded, data = load_splits_dir(data_dir)

    if not os.path.exists(mmsplice_baseline_dir):
        # clone MMSplice git repo
        url = "https://github.com/gagneurlab/MMSplice_MTSplice.git"
        dest = mmsplice_baseline_dir
        subprocess.run(["git", "clone", url, dest], check=True)

    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    
    mmsplice_baseline_model_dir = os.path.join(
        mmsplice_baseline_dir,
        "mmsplice",
        "models",
    )
    mmsplice_baseline = get_saved_mmsplice(
        saved_model_path=mmsplice_baseline_model_dir
    )
    mmsplice_retrained = get_saved_mmsplice(
        saved_model_path=mmsplice_baseline_model_dir
    )
    predictions_base = {}
    predictions_rt = {}

    for split in splits:
        x = data[f"x_{split}"] 
        predictions_base[split] = mmsplice_baseline.predict(x)
    
    mmsplice_retrained.load_weights(mmsplice_rt_weights_path)
    for split in splits:
        x = data[f"x_{split}"] 
        predictions_rt[split] = mmsplice_retrained.predict(x)
    
    
    predictions_df = {
        "Variant_ID" : [],
        "Reference_ID" : [],
        "Intron1 Size" : [],
        "Baseline_MMSplice_Predicted_Delta_Logit" : [],
        "Retrained_MMSplice_Predicted_Delta_Logit" : [],
        "True_Delta_Logit" : [],
        "Event ID" : [],
        "Split" : [],
    }

    for split in splits:
        predictions_df = add_predictions(
            predictions_df=predictions_df,
            retrained=predictions_rt[split],
            baseline=predictions_base[split],
            y=data[f"y_{split}"],
            metadata=data[f"metadata_{split}"],
            split_name=split.title(),
        )

    predictions_df = pd.DataFrame(predictions_df)
    predictions_path = os.path.join(
        output_dir,
        "mmsplice_predictions.csv"
    )
    if debug:
        breakpoint()
        " check predictions path "
    predictions_df.to_csv(predictions_path, index=False)
    logging.info(
        f"Saved predictions dataframe to "
        f"{predictions_path}"
    )

    logging.info("done")

