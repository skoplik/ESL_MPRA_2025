#!/bin/bash
mmsplice_splits_dir="../../Figure_3/model_retraining/data_splits/mmsplice/mmsplice14"
mmsplice_predictions_path="../../Figure_3/MMSplice/mmsplice_predictions/mmsplice_predictions.csv"
output_dir="../../Figure_3/MMSplice/mmsplice_predictions"
thresholds="0.2,1.0"
split="Test"
drop_double_vars="False"
err="MSE"
