#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --time=72:00:00
#SBATCH --mem=40G
#SBATCH --error=download_zenodo_data.sh.%J.err
#SBATCH --output=download_zenodo_data.sh.%J.out
#SBATCH -p yu
#SBATCH --gres=gpu:1


# Always use the newest published version of the Zenodo record
# (concept record 24405976). The API redirects "latest" to its record number.
record=$(curl -sSL -o /dev/null -w '%{url_effective}' "https://zenodo.org/api/records/24405976/versions/latest" | sed 's|.*/||')
if [[ ! "$record" =~ ^[0-9]+$ ]]; then
    echo "Could not look up the latest Zenodo record (got: $record)" >&2
    exit 1
fi
echo "Using Zenodo record $record"
url="https://zenodo.org/records/$record/files/skoplik-ESL_MPRA_2025-ffcb00a.zip?download=1"
archive="ESL_MPRA_2025_modelling_data.tar.gz"
directory="ESL_MPRA_2025_modelling_data"
if [[ ! -f "$archive" ]]; then
    wget "$url" -O "$archive"
else
    echo "$archive already exists."
fi
if [[ ! -e "$directory" ]]; then
    unzip "$archive"
else
    echo "$directory already exists."
fi
ESL=".."

check_mv() {
    if [[ ! -f "$1" ]]; then
        echo "Does not exist: $1" >&2
        return 1
    fi
    if [[ ! -e "$2" ]]; then
        echo "Does not exist: $2" >&2
        return 1
    fi
    mv "$1" "$2"
}

# Tarballs are moved into place above; unpack them where the figure
# scripts expect to find their contents.
extract() {
    if [[ ! -f "$1" ]]; then
        echo "Does not exist: $1" >&2
        return 1
    fi
    tar -xzf "$1" -C "$(dirname "$1")" && rm -f "$1"
}

check_mv "$directory/Figure_3/AlphaGenome/alphagenome_1Mb/alphagenome_1Mb.tar.gz" \
    "$ESL/Figure_3/AlphaGenome/alphagenome_1Mb"
check_mv "$directory/Figure_3/AlphaGenome/alphagenome_16kb/alphagenome_16kb.tar.gz" \
    "$ESL/Figure_3/AlphaGenome/alphagenome_16kb"
check_mv "$directory/Figure_3/AlphaGenome/alphagenome_cell/all_ontology_predictions.tar.gz" \
    "$ESL/Figure_3/AlphaGenome/alphagenome_cell"
check_mv "$directory/Figure_3/SpliceAI/spliceai_predictions.tar.gz" \
    "$ESL/Figure_3/SpliceAI"
check_mv "$directory/Figure_3/MMSplice/mmsplice_predictions.tar.gz" \
    "$ESL/Figure_3/MMSplice"
check_mv "$directory/Figure_3/MTSplice/mtsplice_predictions.tar.gz" \
    "$ESL/Figure_3/MTSplice"
check_mv "$directory/Figure_3/Pangolin/pangolin_predictions.tar.gz" \
    "$ESL/Figure_3/Pangolin"
check_mv "$directory/Figure_3/HAL/hal_predictions.tar.gz" \
    "$ESL/Figure_3/HAL"
check_mv "$directory/Figure_3/model_retraining/data_splits.tar.gz" \
    "$ESL/Figure_3/model_retraining"
check_mv "$directory/Figure_3/filters.tar.gz" \
    "$ESL/Figure_3"
check_mv "$directory/Data_Pre-Processing/05_23_2026_st_corrected.csv.gz" \
    "$ESL/Data_Pre-Processing"
check_mv "$directory/Data_Pre-Processing/supertable_ClinVar_matched_in_supertable.tsv.gz" \
    "$ESL/Data_Pre-Processing"
check_mv "$directory/Data_Pre-Processing/Post-process_STAR_PSIs/output/05_23_2026_SI_alt_transcript_psi.csv.gz" \
    "$ESL/Data_Pre-Processing/Post-process_STAR_PSIs/output"
check_mv "$directory/Data_Pre-Processing/Post-process_STAR_PSIs/output/05_23_20261_e-2_ALL_WTS_VARS_NO_DELTAS_with_SI.csv.gz" \
    "$ESL/Data_Pre-Processing/Post-process_STAR_PSIs/output"
check_mv "$directory/Data_Pre-Processing/Post-process_STAR_PSIs/output/merged_05_23_2026.csv.gz" \
    "$ESL/Data_Pre-Processing/Post-process_STAR_PSIs/output"

extract "$ESL/Figure_3/AlphaGenome/alphagenome_1Mb/alphagenome_1Mb.tar.gz"
extract "$ESL/Figure_3/AlphaGenome/alphagenome_16kb/alphagenome_16kb.tar.gz"
extract "$ESL/Figure_3/AlphaGenome/alphagenome_cell/all_ontology_predictions.tar.gz"
extract "$ESL/Figure_3/SpliceAI/spliceai_predictions.tar.gz"
extract "$ESL/Figure_3/MMSplice/mmsplice_predictions.tar.gz"
extract "$ESL/Figure_3/MTSplice/mtsplice_predictions.tar.gz"
extract "$ESL/Figure_3/Pangolin/pangolin_predictions.tar.gz"
extract "$ESL/Figure_3/HAL/hal_predictions.tar.gz"
extract "$ESL/Figure_3/model_retraining/data_splits.tar.gz"
extract "$ESL/Figure_3/filters.tar.gz"

# Added in v2.0.3: the remaining script inputs, stored at their repo paths.
# ADDITIONAL_DATA_MANIFEST_v2.0.3.tsv inside the tarball lists each file with its md5.
extra="ESL_MPRA_2025_additional_data_v2.0.3.tar.gz"
if [[ ! -f "$extra" ]]; then
    wget "https://zenodo.org/records/$record/files/$extra?download=1" -O "$extra"
else
    echo "$extra already exists."
fi
tar -xzf "$extra" -C "$ESL"

echo "DONE"
