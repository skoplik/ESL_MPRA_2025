
# derived from MTSplice GitHub
# https://github.com/gagneurlab/MMSplice_MTSplice/blob/master/mmsplice/mtsplice.py
TISSUES = [
    "Retina - Eye", "RPE/Choroid/Sclera - Eye", "Subcutaneous - Adipose",
    "Visceral (Omentum) - Adipose", "Adrenal Gland", "Aorta - Artery",
    "Coronary - Artery", "Tibial - Artery", "Bladder", "Amygdala - Brain",
    "Anterior cingulate - Brain", "Caudate nucleus - Brain",
    "Cerebellar Hemisphere - Brain", "Cerebellum - Brain", "Cortex - Brain",
    "Frontal Cortex - Brain", "Hippocampus - Brain", "Hypothalamus - Brain",
    "Nucleus accumbens - Brain", "Putamen - Brain",
    "Spinal cord (C1) - Brain", "Substantia nigra - Brain",
    "Mammary Tissue - Breast", "EBV-xform lymphocytes - Cells",
    "Leukemia (CML) - Cells", "Xform. fibroblasts - Cells",
    "Ectocervix - Cervix", "Endocervix - Cervix", "Sigmoid - Colon",
    "Transverse - Colon", "Gastroesoph. Junc. - Esophagus",
    "Mucosa - Esophagus", "Muscularis - Esophagus", "Fallopian Tube",
    "Atrial Appendage - Heart", "Left Ventricle - Heart", "Cortex - Kidney",
    "Liver", "Lung", "Minor Salivary Gland", "Skeletal - Muscle",
    "Tibial - Nerve", "Ovary", "Pancreas", "Pituitary", "Prostate",
    "Not Sun Exposed - Skin", "Sun Exposed (Lower leg) - Skin",
    "Ileum - Small Intestine", "Spleen", "Stomach", "Testis", "Thyroid",
    "Uterus", "Vagina", "Whole Blood"
]
tissue_mapping = {
    "HEK293" : ["Cortex - Kidney"],
    "HeLa" : ["Uterus", "Ectocervix - Cervix", "Endocervix - Cervix"],
    "K562" : ["Leukemia (CML) - Cells"],
    "MCF7" : ["Mammary Tissue - Breast"],
    "HMC3" : [tissue for tissue in TISSUES if "Brain" in tissue] 
}


def get_tissue_indexes(keys, tissue_index_map):
    """Get baseline weights for the final dense layer"""
    return [tissue_index_map[i] for i in keys]


def get_all_tissues_indexes(
        tissues=TISSUES,
        tissue_map=tissue_mapping
    ):
    tissue_index_map = {}
    for i in range(len(tissues)):
        tissue_index_map[tissues[i]] = i
    HEK_tissues =  tissue_map["HEK293"]
    HeLa_tissues = tissue_map["HeLa"]
    K562_tissues = tissue_map["K562"]
    MCF7_tissues = tissue_map["MCF7"]
    HMC3_tissues = tissue_map["HMC3"]
    tissue_indexes = [
        get_tissue_indexes(i, tissue_index_map) 
        for i in [
            HEK_tissues,
            HeLa_tissues,
            K562_tissues,
            MCF7_tissues,
            HMC3_tissues
        ]
    ]
    return tissue_indexes
