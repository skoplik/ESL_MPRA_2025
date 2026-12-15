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
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model

# don't change this path, will import from model retraining
model_comparison = os.path.dirname(__file__)
figure3 = os.path.dirname(model_comparison)
model_retraining = os.path.join(figure3, "model_retraining")
project = os.path.join(model_retraining, "P000--Exon_Skipping_Library")
sys.path.append(project)
figure_3 = os.path.dirname(model_comparison)
esl_mpra = os.path.dirname(figure_3)
if esl_mpra not in sys.path:
    sys.path.append(esl_mpra)

from mmsplice_retraining.mmsplice_model.mmsplice_build import (
    get_saved_model as get_saved_mmsplice,
)
from mtsplice_retraining.model_evaluation.mtsplice_predictor import (
    MTSplicePredictor
)
from src.load_data import load_splits_dir
from src.esl import Expit
from mtsplice_retraining.plotting import save_model_predictions
from mtsplice_retraining.mtsplice_model.mt_splice_combiner import (
    combine_models_scale
)
from mtsplice_retraining.tsplice_model.tsplice_build import get_single_model_custom_loss


from Figure_3.cell_type_specific.gtex_tissues import (
    TISSUES,
    tissue_mapping,
    get_all_tissues_indexes,
)


def get_baseline_wts(dense_wts, tissue_indexes):
    """
    extracts baseline weights for the final dense
    (weights and bias), according to the tissue
    indexes. The shape changes from (32, 56)
    to (32, 5), where 32 is the dimensions of 
    the previous hidden layer and 56 or 5 are
    the numbers of target cell types.
    """
    wts = np.zeros((32, 5))
    bias = np.zeros((5,))
    for i in range(len(tissue_indexes)):
        outputs = []
        for j in tissue_indexes[i]:
            # get the current vector mapping 32 inputs to 1 tissue type
            wts[:, i] += (dense_wts.weights[0][:,j])
            bias[i] += dense_wts.weights[1][j]
        # average across all the tissues of that cell type
        # (e.g. brain tissues for HMC3)
        wts[:, i] /= len(tissue_indexes[i])
        bias[i] /= len(tissue_indexes[i])        
    return wts, bias


help_="""
Script to remake predictions csv
"""
inputs = [
    "mmsplice_weights_path=",
    "mmsplice_module=",
    "tsplice_weights_dir=",
    "tsplice_weights_files=",
    "tsplice_data_dir=",
    "mtsplice_data_dir=",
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
        mmsplice_weights_path = (
            "/storage/yu/Projects/P000--ESL_continuation"
            "/GitHub/P000--Exon_Skipping_Library"
            "/models/mmsplice_revised/mmsplice139/"
            "MMSplice_delta_logit_PSI_model_retrained_revised139.keras"
        )
        mmsplice_module = (
            "/storage/yu/Projects/P000--ESL_continuation"
            "/GitHub/P000--Exon_Skipping_Library/MMSplice_MTSplice"
        )
        tsplice_data_dir = (
            "/storage/yu/Projects/P000--ESL_continuation"
            "/GitHub/P000--Exon_Skipping_Library/models"
            "/data/merged_mm_mt_splice_logit_tsplice_split2"
        )
        tsplice_weights_dir = (
            "/storage/yu/Projects/P000--ESL_continuation"
            "/GitHub/P000--Exon_Skipping_Library/models"
            "/mtsplice_revised/mtsplice_ensemble14"
        )
        tsplice_weights_files = [
            "TSplice_Ensemble_0_delta_logit_PSI.hdf5",
            "TSplice_Ensemble_1_delta_logit_PSI.hdf5",
            "TSplice_Ensemble_2_delta_logit_PSI.hdf5",
            "TSplice_Ensemble_3_delta_logit_PSI.hdf5"
        ]
        mtsplice_data_dir = (
            "/storage/yu/Projects/P000--ESL_continuation"
            "/GitHub/P000--Exon_Skipping_Library/models/data"
            "/merged_mm_mt_splice_logit_mtsplice_split2"
        )
        output_dir = (
            "/storage/yu/Projects/P000--ESL_continuation"
            "/Analysis/model_comparison/DEBUG"
        )
        splits = ("val",)
    else:
        mmsplice_weights_path = opts["--mmsplice_weights_path"]
        mmsplice_module = opts["--mmsplice_module"]
        tsplice_data_dir = opts["--tsplice_data_dir"]
        tsplice_weights_dir = opts["--tsplice_weights_dir"]
        tsplice_weights_files = opts["--tsplice_weights_files"].split(",")
        mtsplice_data_dir = opts["--mtsplice_data_dir"]
        output_dir = opts["--output_dir"]
        splits = ("train", "val", "test")
        print(opts, flush=True)

    try:
        import mmsplice
    except ModuleNotFoundError:
        if not os.path.exists(mmsplice_module):
            # clone MMSplice git repo
            url = "https://github.com/gagneurlab/MMSplice_MTSplice.git"
            dest = mmsplice_module
            subprocess.run(["git", "clone", url, dest], check=True)
        sys.path.append(mmsplice_module)
        import mmsplice

    _, tsplice_data = load_splits_dir(tsplice_data_dir)
    _, mtsplice_data = load_splits_dir(mtsplice_data_dir)
    mmsplice_baseline = get_saved_mmsplice()
    mmsplice_retrained = get_saved_mmsplice()
    mmsplice_retrained.load_weights(mmsplice_weights_path)
    tsplice_ensemble_baseline = []
    tsplice_ensemble_retrained = []
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    # Get the weigths by aggregating across the relevant cell types
    # for the 5 cancer cell lines
    tissue_indexes = get_all_tissues_indexes()

    mtsplice_saved = mmsplice.mtsplice.MTSplice()
    for model_indx in range(4):
        tsplice_ensemble_baseline.append(get_single_model_custom_loss(
            model_indx=model_indx,
            scale="logit",
            mt_splice=mtsplice_saved.mtsplice_models,
            MMSplice_MTSplice_path=mmsplice_module,
        ))

    extracted_wts = [
        get_baseline_wts(
            mtsplice_saved.mtsplice_models[i].layers[-1],
            tissue_indexes
        ) 
        for i in range(len(mtsplice_saved.mtsplice_models))
    ]
    for m, model in enumerate(tsplice_ensemble_baseline):
        for i in model.layers:
            if "model" in i.name or "functional" in i.name:
                i.layers[-1].set_weights(extracted_wts[m])
                print("set layer:", i.layers[-1].name)
                break

    inL = Input(shape = (400,4),  name = "mt_splice_inL")
    inR = Input(shape = (400,4),  name = "mt_splice_inR")
    out_b = [
        model([inL, inR])
        for model in tsplice_ensemble_baseline
    ]
    for i, out in enumerate(out_b):
        while isinstance(out_b[i], list):
            out_b[i] = out_b[i][0]
    out_final_layer = tf.keras.layers.Lambda(
        lambda x : (x[0] + x[1] + x[2] + x[3]) / 4.0,
        name = "ensemble_mean"
    )
    base_final_out = out_final_layer(out_b)
    tsplice_baseline = Model(
        inputs = [inL, inR],
        outputs = [base_final_out]
    )
    kwargs = {
        "tsplice_base_scale" : "dlogit",
        "mtsplice_base_scale" : "logit",
        "mmsplice_retrained" : "",
        "tsplice_output_scales" : ["dlogit"],
        "mtsplice_output_scales" : ["logit"],
        "debug" : debug,
    }
    mtsplice_predictor = MTSplicePredictor(
        tsplice_data,
        mtsplice_data,
        **kwargs,
    )
    mtsplice_predictor.add_model(
        tsplice_baseline, 
        model_name="tsplice",
        version_t="baseline",
        version_mm="baseline",
        version_mt="",
        head="ensemble",
    )

    mtsplice_saved2 = mmsplice.mtsplice.MTSplice()
    for model_indx in range(4):
        model = get_single_model_custom_loss(
            model_indx=model_indx,
            scale="logit",
            mt_splice=mtsplice_saved2.mtsplice_models,
            MMSplice_MTSplice_path=mmsplice_module,
        )
        if (str(model_indx) not in
            tsplice_weights_files[model_indx].split(".")[0]):
            raise FileNotFoundError(
                f"model index {model_indx} not found in "
                f"tsplice_weights_files {tsplice_weights_files}")
        model.load_weights(os.path.join(
            tsplice_weights_dir,
            tsplice_weights_files[model_indx],
        ))
        tsplice_ensemble_retrained.append(model)

    out_final_layer2 = tf.keras.layers.Lambda(
        lambda x : (x[0] + x[1] + x[2] + x[3]) / 4.0,
        name = "ensemble_mean"
    )

    inL = Input(shape = (400,4),  name = "mt_splice_inL")
    inR = Input(shape = (400,4),  name = "mt_splice_inR")
    out_rt = [
        model([inL, inR])
        for model in tsplice_ensemble_retrained
    ]
    for i, out in enumerate(out_rt):
        while isinstance(out_rt[i], list):
            out_rt[i] = out_rt[i][0]

    rt_final_out = out_final_layer2(out_rt)
    tsplice_retrained = Model(
        inputs = [inL, inR],
        outputs = [rt_final_out]
    )

    mtsplice_predictor.add_model(
        tsplice_retrained, 
        model_name="tsplice",
        version_t="retrained",
        version_mm="retrained",
        version_mt="retrained",
        head="ensemble",
    )

    mtsplice_baseline = combine_models_scale(
        mmsplice_baseline,
        tsplice_baseline
    )
    mtsplice_retrained = combine_models_scale(
        mmsplice_retrained,
        tsplice_retrained
    )
    mtsplice_predictor.add_model(
        mtsplice_baseline, 
        model_name="mtsplice",
        version_t="baseline",
        version_mm="baseline",
        version_mt="",
        head="",
    )
    mtsplice_predictor.add_model(
        mtsplice_retrained, 
        model_name="mtsplice",
        version_t="retrained",
        version_mm="retrained",
        version_mt="retrained",
        head="",
    )
    mtsplice_predictor.predict_data()
    if debug:
        breakpoint()
    save_model_predictions.save_predictions_as_csv(
        mtsplice_predictor,
        metadata=tsplice_data, # use entire data since it has metadata keys
        model="tsplice",
        output_dir=output_dir,
    )
    save_model_predictions.save_predictions_as_csv(
        mtsplice_predictor,
        metadata=mtsplice_data, # use entire data since it has metadata keys
        model="mtsplice",
        output_dir=output_dir,
    )

    if debug:
        breakpoint()

    ####



    logging.info("done")

