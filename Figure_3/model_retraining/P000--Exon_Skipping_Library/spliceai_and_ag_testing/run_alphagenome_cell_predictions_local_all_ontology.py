# Imports (from alphagenome quickstart)
import os
import getopt
import sys
from tqdm import tqdm
from collections import defaultdict, Counter
import numpy as np
import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

_help="""
Inputs:
    alphagenome_path
        where the alphagenome module is located, if it cannot be imported
    all_samples_path
        data with all samples, not necessarily matched to reference
    output_tsv
        path to output ag predictions and true values
    alphagenome_method 
        by default, predicts using predict_sequence
        on the variable region flanked
        by smn2 introns and citrine exons and 
        ~500kb context as N. Can also use
        'interval' to predict assuming the exon 
        is in the genomic context.
    alphagenome_context
        power of 2 amount of nucleotide context
        to add (including the input)
Outputs:
    the output is saved into output_tsv
"""


## Import Project
if __name__ == "__main__":
    import sys
    import os
    import getopt
    try:
        # try to import
        # (e.g. if PYTHONPATH is set or installed via pip install -e)
        import src 
    except ModuleNotFoundError:
        # search parent directories for project name
        project_name = "P000--Exon_Skipping_Library"
        node = os.path.dirname(__file__)
        for i in range(5): # max depth
            tree, node = os.path.split(node)
            if node == project_name:
                break 
            else:
                node = tree
        PROJECT_ROOT = os.path.join(tree, node)
        if node != project_name:
            # couldn't find project folder 
            raise ModuleNotFoundError(
                f"Could not find project directory {PROJECT_ROOT}"
            )
        if PROJECT_ROOT not in sys.path:
            sys.path.append(PROJECT_ROOT)

try:
    from src.esl import logit, clip
except ModuleNotFoundError:
    print("appending p000 path to sys")
    sys.path.append("..")
            


# see test_alphagenome_cell.ipynb
ontology_terms={
    "HEK293" : "UBERON:0001225", # kidney cortex
    "HeLa" : "EFO:0002791", # HeLa
    "K562" : "EFO:0002067", # K562
    "MCF7" : "EFO:0001203", # MCF7
    "HMC3" : "UBERON:0000955", # brain tissue
}  


def build_metadata_keys(
        metadata,
        cell_ontology,
        debug=False
    ):
    """
    Use metadata to extract indices of
    all ontologies with + strand and
    polyA plus track
    """
    metadata = metadata.reset_index()
    mapping = {}
    ontology_list = metadata["ontology_curie"].tolist()
    count = Counter(ontology_list)
    ont_type = {}
    for i, row in metadata.iterrows():
        name = row["name"]
        strand = row.get("strand", "+")
        ont = row["ontology_curie"]
        source = row["data_source"]
        key = (strand, ont, source)
        ont_type[key] = i
    ontology_mapping = {}
    for ont in ontology_list:
        if ("+", ont, "gtex") in ont_type:
            i = ont_type[("+", ont, "gtex")]
            ontology_mapping[ont] = i
        elif ("+", ont, "encode") in ont_type:
            i = ont_type[("+", ont, "encode")]
            ontology_mapping[ont] = i
        else:
            print(f"ontology not found {ont}")
            breakpoint()
    return ontology_mapping


from src.utils.parsing import bool_map, ErrorWrapper
from src.load_data import read_csvs

from src.esl import (
    logit,
    cell_types,
    cell_types2
)
from src.esl import (
    SMN2_INTRON6,
    SMN2_INTRON7
)
from src.esl import (
    CITRINE_EXON1,
    CITRINE_EXON2
)

alphagenome_path = None
if __name__ == "__main__":
    opts, args = getopt.getopt(sys.argv[1:],"", [
        "alphagenome_path=",
        "all_samples_path=",
        "output_tsv=",
        "inference_method=",
        "alphagenome_context=",
        "conversion_method=",
        "parallel_split=",
        "missing_value_fill=",
        "n_gpus=",
        "help",
        "debug",
    ])
    opts = dict(opts)
    opts = ErrorWrapper(opts, max_printout_size=500)
    if "--help" in opts:
        print(_help)
        sys.exit(0)

    if "--debug" in opts:
        debug = True
        alphagenome_path = os.path.join(
            "/storage", "yu", "Projects",
            "P000--ESL_continuation",
            "GitHub",
            "P000--Exon_Skipping_Library",
            "models", "alphagenome",
        )
        all_samples_path = os.path.join(
            "/storage", "yu", "Projects",
            "P000--ESL_continuation",
            "Figures_SK",
            "General_preprocessing",
            "output_5_23_2026",
            "05_23_20261_e-2_ALL_WTS_VARS_NO_DELTAS_with_SI.csv",
        )
        output_tsv = "alphagenome_all_ontology_psi_predictions.tsv"
        # AlphaGenome will not predict SPLICE_SITES cell type effects
        inference_method = "SPLICE_SITES" 
        alphagenome_context = 14
        prediction_acc_offset = 0
        prediction_don_offset = 0
        use_strand_info = False
        conversion_method = "min"
        parallel_split = 1
    # Load model (from alphagenome finetune)
    else:
        print(opts, flush=True)
        debug = False
        alphagenome_path = opts["--alphagenome_path"]
        alphagenome_path = os.path.abspath(alphagenome_path)
        all_samples_path = opts["--all_samples_path"]
        output_tsv = opts["--output_tsv"]
        inference_method = opts.get("--inference_method", "default")
        alphagenome_context = int(opts["--alphagenome_context"])
        conversion_method = opts.get("--conversion_method", "min")
        parallel_split = opts.get("--parallel_split", "")
        missing_value_fill = opts.get("--missing_value_fill", "")
        if not missing_value_fill or missing_value_fill == "nan":
            missing_value_fill = np.nan
        else:
            missing_value_fill = float(missing_value_fill)
        if not parallel_split:
            parallel_split = None
        else:
            parallel_split = int(parallel_split)
        n_gpus = opts.get("--n_gpus", "")
        if not n_gpus:
            n_gpus = 4
        else:
            n_gpus = int(n_gpus)
    opts.check_inputs()


try:
    from alphagenome.data import gene_annotation
except ModuleNotFoundError:
    if alphagenome_path is not None:
        sys.path.append(alphagenome_path)
    else:
        raise ModuleNotFoundError(
            "Cannot import alphagenome and path not provided"
        )
    
from alphagenome.data import gene_annotation
from alphagenome.data import genome
from alphagenome.data import transcript as transcript_utils
from alphagenome.visualization import plot_components
from alphagenome_research.model import dna_model

import matplotlib
import numpy as np
import pandas as pd
import orbax.checkpoint as ocp
from alphagenome.models import dna_client


def split_df_parallel(df, parallel_split, n_workers=4):
    """
    Split dataframe into four to process in parallel.
    """
    if parallel_split is None:
        return df
    N = len(df)
    tasks = N // n_workers
    if tasks == 0:
        return df
    start = parallel_split * tasks
    end = (parallel_split + 1) * tasks
    if parallel_split == n_workers - 1:
        end = len(df)
    return df.iloc[start : end]


def compute_context_splice_scores(seq, context = 14, cell_ontology=None):
    if cell_ontology is None:
        cell_ontology = [ontology_terms[c] for c in cell_types]
    seq_len = min(context, 20)
    seq_len = 2 ** seq_len
    center = seq_len // 2
    padded = seq.center(seq_len, 'N')
    offset = center - len(seq) // 2
    out = model.predict_sequence(
        sequence=padded,
        organism=dna_model.Organism.HOMO_SAPIENS,
        requested_outputs={dna_model.OutputType.SPLICE_SITE_USAGE},
        ontology_terms=cell_ontology,
    )
    return out.splice_site_usage.values, out.splice_site_usage.metadata, offset


def plus_sign(num):
    if num > 0:
        return "+" + str(num)
    return str(num)


def usage_to_psi(
        usage_matrix,
        exon_start,
        exon_end, 
        context_offset,
        index_offset_5p=0,
        index_offset_3p=0,
        conversion_method="min",
    ):
    """
    Simple function to approximate PSI as the
    mean of the exon boundaries predicted usage. 
    """
    site_3p = context_offset + exon_start - 1 + index_offset_3p
    site_5p = context_offset + exon_end - 1 + index_offset_5p
    acc_scores = usage_matrix[site_5p]
    don_scores = usage_matrix[site_3p]
    if not conversion_method or conversion_method == "min":
        psi = min(acc_scores, don_scores)
    elif conversion_method == "mean":
        psi = (acc_scores + don_scores) / 2
    index_offset_5p = plus_sign(index_offset_5p)
    index_offset_3p = plus_sign(index_offset_3p)
    return {
        f"psi_{index_offset_5p}_{index_offset_3p}_{conversion_method}" : psi,
        f"5p_{index_offset_5p}_{conversion_method}" : don_scores,
        f"3p_{index_offset_3p}_{conversion_method}" : acc_scores,
    }


def compute_df_cell_dlogit(cell_df):
    """
    Computes cell dlogits for a pandas dataframe.
    The dataframe must have only PSI columns.
    """
    cell_psi = cell_df.to_numpy()
    n = len(cell_psi)
    cell_psi = cell_psi.astype(np.float32)
    cell_psi = clip(cell_psi)
    mean_cell = np.mean(cell_psi, axis=1)
    mean_cell = np.reshape(mean_cell, (n, 1))
    mean_cell_logit = logit(mean_cell)
    cell_dlogit = logit(cell_psi) - mean_cell_logit
    outputs = {"dlogit" : cell_dlogit,
               "logit" : logit(cell_psi),
               "psi" : cell_psi,
               "dpsi" : cell_psi - mean_cell}
    return outputs


def get_sequence_info(
        row,
        ref_var,
        ag_seq_context,
    ):
    """
    Builds full sequence from introns and exons
    plus AlphaGenome context.
    Returns the full sequence and the exon start ends
    in order to extract the splice site predictions.
    """
    key = "_ref" if ref_var == "ref" else ""
    core = (
        row["intron1" + key]
        + row["exon" + key]
        + row["intron2" + key]
    )
    prefix, suffix = ag_seq_context
    full  = prefix + core.upper().replace("U", "T") + suffix
    exon_start = len(prefix) + len(row["intron1" + key])
    exon_end = exon_start + len(row["exon" + key]) - 1
    return {
        "full" : full,
        "exon_start" : exon_start,
        "exon_end" : exon_end,
        "intron1_len" : len(row["intron1" + key]),
        "exon_len" : len(row["exon" + key]),
    }


def model_inference(
        seq_info,
        ag_info,
        ontology_terms,
        inference_method="SPLICE_JUNCTIONS",
    ):
    """
    Pads sequence with N's
    Calls model on splice junctions track
    """
    seq = seq_info["full"]
    context = ag_info["context"]
    seq_len = min(context, 20)
    seq_len = 2 ** seq_len
    center = seq_len // 2
    padded = seq.center(seq_len, 'N')
    offset = center - len(seq) // 2
    out = model.predict_sequence(
        sequence=padded,
        organism=dna_model.Organism.HOMO_SAPIENS,
        requested_outputs={
            dna_model.OutputType.__dict__[inference_method]
        },
        ontology_terms=ontology_terms,
    )
    values = out.__dict__[inference_method.lower()].values
    metadata = out.__dict__[inference_method.lower()].metadata
    if values is None or metadata is None:
        breakpoint()
    return values, metadata, offset, out


def calc_usage_psi(
        ag_predictions,
        seq_info,
        ag_info,
        tissue_mapping,
        ontology_terms,
        conversion_method="mean",
    ):
    """
    Returns the splice site usage (PSI) for each cell_type.
    """
    values, metadata, offset, out = model_inference(
        seq_info=seq_info,
        ag_info=ag_info,
        ontology_terms=ontology_terms,
        inference_method="SPLICE_SITE_USAGE",
    )
    exon_start = seq_info["exon_start"]
    exon_end = seq_info["exon_end"]
    output = defaultdict(list)
    for ont in ontology_terms:
        ind = tissue_mapping[ont]
        probabilities = usage_to_psi(
            values[:,ind],
            exon_start,
            exon_end,
            context_offset=offset,
            conversion_method=conversion_method,
            index_offset_5p=0,
            index_offset_3p=0,
        )
        for key in probabilities:
            ag_predictions[ont+"_"+key].append(probabilities[key])
    return ag_predictions


def junction_from_context(ag_info):
    """
    Calculate the expected skipping/exclusion
    junction, which doesn't change given the constant
    synthetic context and 161-nt variable region
    """
    alphagenome_context = ag_info["context"]
    prefix_len = len(CITRINE_EXON1) + len(SMN2_INTRON6)
    suffix_len = len(SMN2_INTRON7) + len(CITRINE_EXON2)
    context_size = ((2 ** alphagenome_context)) - prefix_len - suffix_len - 161
    context_size = context_size // 2
    skipping_junction = (
        context_size + len(CITRINE_EXON1),
        context_size + prefix_len + 161 + suffix_len - len(CITRINE_EXON2)
    )
    return skipping_junction


def junctions_to_psi(
        junctions,
        seq_info,
        tissue_info,
        skipping_junction=(7929, 8775),
        missing_value_fill=np.nan,
    ):
    """
    Main function to compute PSI from the 
    SPLICE_JUNCIONS track.
   
    computes the usage using the minimum of 
    the PSI5 and PSI3 predictions, although
    in most cases only one such value is
    reported.

    The PSI is given by the included proportion
    divided by the sum of included and excluded
    predicted proportions.

    Excluded predicted proportions are given 
    by the predictions at the skipping junction.
    It should be defined once, but can be passed
    in as well.
 
    If excluded proportions are not found, the PSI
    will be np.nan, not 0. 
    
    If neither 5p not 3p junctions are reported by
    the model, the PSI will be 0.
    """
    junction_5p = (
        skipping_junction[0],
        skipping_junction[0] + len(SMN2_INTRON6) + seq_info["intron1_len"]
    )
    junction_3p = (
        (
            skipping_junction[0]
            + len(SMN2_INTRON6)
            + seq_info["intron1_len"]
            + seq_info["exon_len"]
        ),
        skipping_junction[1]
    )
    n_junctions = len(junctions.junctions)
    if not n_junctions:
        return {t: np.nan for t in tissue_info}
    n_tissues = junctions.values.shape[-1]
    total_reads = np.zeros((n_tissues, ))
    def tissue_array():
        return np.ones((n_tissues,)) * missing_value_fill
    excl_reads = tissue_array()
    incl_reads_3p = tissue_array()
    incl_reads_5p = tissue_array()
    for j_idx in range(n_junctions):
        junction_start = junctions.junctions[j_idx].start
        junction_end = junctions.junctions[j_idx].end
        if (junction_start, junction_end) == skipping_junction:
            excl_reads = junctions.values[j_idx]
        elif (junction_start, junction_end) == junction_5p:
            incl_reads_5p = junctions.values[j_idx]
        elif (junction_start, junction_end) == junction_3p:
            incl_reads_3p = junctions.values[j_idx]
    cell_psi = {}
    for t in tissue_info:
        t_idx = tissue_info[t]
        if t_idx > len(excl_reads) - 1:
            "index error"
            breakpoint()
        if np.isnan(excl_reads[t_idx]):
            cell_psi[t] = np.nan
        else:
            # get the minimum and
            # change to 0 if both are nan
            incl = np.nanmin(
                [incl_reads_5p[t_idx],
                incl_reads_3p[t_idx]]
            )
            incl = np.nanmax(
                [incl,
                0.0]
            )
            excl = excl_reads[t_idx]
            psi = incl / (incl + excl)
            cell_psi[t] = psi
    return cell_psi


def calc_junction_psi(
        ag_predictions,
        seq_info,
        ag_info,
        tissue_mapping,
        ontology_terms,
        conversion_method="min",
        missing_value_fill=np.nan,
    ):
    """
    Wrapper function for calling the model
    and computing PSI values from the predictions. 
    """
    context = ag_info["context"]
    skipping_junction = ag_info.get("skipping_junction", None)
    if skipping_junction is None:
        skipping_junction = junction_from_context(ag_info)
    values, metadata, offset, out = model_inference(
        seq_info,
        ag_info,
        ontology_terms,
        inference_method="SPLICE_JUNCTIONS", 
    )
    junctions = out.splice_junctions
    cell_psi = junctions_to_psi(
        junctions,
        seq_info,
        tissue_mapping,
        skipping_junction=skipping_junction,
        missing_value_fill=missing_value_fill,
    )
    for cell in cell_psi:
        ag_predictions[cell+"_psi"].append(cell_psi[cell])
    return ag_predictions


def to_df(
        df,
        row,
        ag_results,
        true_data,
        write_path="",
        header_written=True,
    ):
    # TODO: reinplement header_written and write_path
    # functionality (write at each iteration)
    """
    turns current row alphagenome predictions
    and metadata into a dataframe, then adds to 
    df and appends to the given path if non empty.
    """
    df["Reference"].append(str(row["Reference"]))
    df["snp"].append(str(row["snp"]))
    df["event_id"].append(str(row["event_id_161"]))
    for i, cell in enumerate(cell_types):
        df[f"experimental_{cell}_dlogit"].append(float(true_data["dlogit"][i]))
        df[f"experimental_{cell}_psi"].append(float(true_data["psi"][i]))
        for key in ag_results:
            df[f"alphagenome_{cell}_{key}"].append(float(ag_results[key][i]))
    if write_path:
        row.to_csv(
            write_path,
            sep='\t',
            mode='a',
            index=False,
            header=not header_written
        )
    return df


def save_df(df, file_path):
    if file_path.endswith(".tsv"):
        df.to_csv(file_path, sep='\t', index=False) 
        print("saving .tsv to:", file_path)
    elif file_path.endswith(".csv"):
        df.to_csv(file_path, index=False)
        print("saving .csv to:", file_path)
    else:
        file_path += ".tsv"
        df.to_csv(file_path, sep='\t', index=False)
        print("saving .tsv to:", file_path)
    return
    


if __name__ == "__main__":
    # Flags to improve determinism.
    os.environ['XLA_FLAGS'] = ' '.join([
        '--xla_gpu_deterministic_ops',
        '--xla_gpu_enable_scatter_determinism_expander=True',
        '--xla_gpu_enable_triton_gemm=False',
    ])
    # Increase GPU and CPU memory to reduce out of memory errors.
    os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.9'

    checkpointer = ocp.StandardCheckpointer()
    params_base, state_base = checkpointer.restore(alphagenome_path)
    default_settings_human = dna_model.default_organism_settings()[
        dna_model.Organism.HOMO_SAPIENS
    ]
    model = dna_model.create(
        alphagenome_path,
        organism_settings={
            dna_model.Organism.HOMO_SAPIENS: default_settings_human
        },
    )
    
    # read in ESL data
    all_samples_df = pd.read_csv(all_samples_path)

    prefix = CITRINE_EXON1 + SMN2_INTRON6
    suffix = SMN2_INTRON7 + CITRINE_EXON2

    SEQ_LEN = dna_client.SEQUENCE_LENGTH_1MB
    CENTER  = SEQ_LEN // 2

    construct_len = len(prefix) + len(suffix) + 161
    dummy_seq_info = {"full" : "N" * construct_len}
    dummy_ag_info = {"context" : 14}

    # === INSPECT TRACKS ONCE ===
    values, splice_meta, _, _ = model_inference(
        seq_info=dummy_seq_info,
        ag_info=dummy_ag_info,
        ontology_terms=None,
        inference_method=inference_method
    )

    if debug:
        print("inspect metadata 2")
        breakpoint()
        " inspect metadata 1 "
    
    # Get metadata
    if "strand" in splice_meta:
        if "Assay title" in splice_meta:
            meta_filt = splice_meta[
                (splice_meta["strand"] == "+")
                & (splice_meta["Assay title"].str.contains("polyA"))
            ]
        else:
            meta_filt = splice_meta[
                splice_meta["strand"] == "+"
            ]
    else:
        meta_filt = splice_meta[
            splice_meta["Assay title"].str.contains("polyA")
        ]
    counter = Counter(meta_filt["ontology_curie"].tolist())
    def remove_encode_dupes(x):
        if counter[x["ontology_curie"]] > 1:
            if x["data_source"] == "encode":
                return False
        return True
    if debug:
        print("check filtered ontology")
        breakpoint()
    

    meta_filt = meta_filt.reset_index()
    meta_filt = meta_filt[meta_filt.apply(remove_encode_dupes, axis=1)]
    
    filtered_ontology = meta_filt["ontology_curie"].tolist()

    values, splice_meta2, _, _ = model_inference(
        seq_info=dummy_seq_info,
        ag_info=dummy_ag_info,
        ontology_terms=filtered_ontology,
        inference_method=inference_method,
    )

    ontology_model_mapping = build_metadata_keys(
        splice_meta2,
        filtered_ontology
    )
    if debug:
        print("ontology key error")
        breakpoint()
    ontology_model_indices = [
        ontology_model_mapping[t]
        for t in filtered_ontology
    ]

    if debug:
        print("inspect metadata 2")
        breakpoint()
        " inspect metadata 2 "

    cell_psi_keys = [
        f"{cell}_pooled_psi_clipped"
        for cell in cell_types2
    ]
    
    header_written = False
    ag_info = {
        "context" : alphagenome_context,
    }
    if debug:
        all_samples_df = all_samples_df.iloc[410:420]
    else:
        all_samples_df = split_df_parallel(all_samples_df, parallel_split)
    if parallel_split is not None:
        output_tsv = output_tsv.replace(".tsv", f"_split_{parallel_split}.tsv")
    ag_info["skipping_junction"] = junction_from_context(ag_info)


    
    ag_predictions = defaultdict(list)
    ag_seq_context = [prefix, suffix]
    final_df = defaultdict(list)
    logging.info("Starting alpha genome predictions")
    for i, row in tqdm(
            all_samples_df.iterrows(), 
            total=len(all_samples_df),
            disable=not sys.stderr.isatty(),
        ):
        ref = row["Reference"]
        ag_predictions["Reference"].append(ref)
        
        seq_info = get_sequence_info(row, "var", ag_seq_context)
        if inference_method == "SPLICE_SITE_USAGE":
            ag_predictions = calc_usage_psi(
                ag_predictions,
                seq_info,
                ag_info,
                tissue_mapping=ontology_model_mapping,
                ontology_terms=filtered_ontology,
                conversion_method=conversion_method,
            )
        elif inference_method == "SPLICE_JUNCTIONS":
            ag_predictions = calc_junction_psi(
                ag_predictions,
                seq_info,
                ag_info,
                tissue_mapping=ontology_model_mapping,
                ontology_terms=filtered_ontology,
                conversion_method=conversion_method,
                missing_value_fill=missing_value_fill,
            )
        elif inference_method == "SPLICE_SITES":
            breakpoint()
        


    ag_predictions = pd.DataFrame(ag_predictions)
    if not debug:
        save_df(ag_predictions, output_tsv)
    else:
        print(" final breakpoint ")
        breakpoint()


    if "strand" in splice_meta2:
        if "Assay title" in splice_meta2:
            meta_filt = splice_meta2[
                (splice_meta2["strand"] == "+")
                & (splice_meta2["Assay title"].str.contains("polyA"))
            ]
        else:
            meta_filt = splice_meta2[
                splice_meta2["strand"] == "+"
            ]
    else:
        meta_filt = splice_meta2[
            splice_meta2["Assay title"].str.contains("polyA")
        ]

    counter = Counter(meta_filt["ontology_curie"].tolist())
    meta_filt = meta_filt.reset_index()
    meta_filt = meta_filt[meta_filt.apply(remove_encode_dupes, axis=1)]
        
    metadata_path = os.path.join(
        os.path.dirname(output_tsv),
        "alphagenome_metadata.tsv" 
    )
    save_df(meta_filt, metadata_path)
    logging.info("Done")

