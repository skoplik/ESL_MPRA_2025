#!/bin/bash
mmsplice_weights_path="../model_retraining/P000--Exon_Skipping_Library/models/mmsplice_revised/mmsplice139/MMSplice_delta_logit_PSI_model_retrained_revised139.keras"
mmsplice_module="../MMSplice/MMSplice_MTSplice"
tsplice_weights_dir="../model_retraining/P000--Exon_Skipping_Library/models/mtsplice_revised/mtsplice_ensemble14"
tsplice_weights_files="TSplice_Ensemble_0_delta_logit_PSI.hdf5,TSplice_Ensemble_1_delta_logit_PSI.hdf5,TSplice_Ensemble_2_delta_logit_PSI.hdf5,TSplice_Ensemble_3_delta_logit_PSI.hdf5"
tsplice_data_dir="../model_retraining/data_splits/tsplice/merged_mm_mt_splice_logit_tsplice_split2"
mtsplice_data_dir="../model_retraining/data_splits/mtsplice/merged_mm_mt_splice_logit_mtsplice_split2"
output_dir="./mtsplice_predictions"
