# CellCleanroom Task Cards

## exact_b_cell_manual

- Risk group: `exact_overlap`
- Dataset family: `cross_tissue_immune`
- Compartment: `b_cell`
- Label field: `Manually_curated_celltype`
- H5AD: `outputs/scgpt_embedding_pilot/b_cell_stratified_donor_label_5000.h5ad`
- Risk evidence: corpus_scgpt_cross_tissue_immune_component

| Feature layer | Random | Donor-heldout | Tissue-heldout | Random - tissue |
| --- | ---: | ---: | ---: | ---: |
| geneformer_v1_embedding | 0.8453 | 0.8318 | 0.7868 | 0.0585 |
| hvg1000_expression | 0.8883 | 0.8767 | 0.8167 | 0.0716 |
| label_prior | 0.2119 | 0.2111 | 0.1761 | 0.0358 |
| scgpt_cp_embedding | 0.4431 | 0.4309 | 0.3978 | 0.0453 |
| uce_33l_embedding | 0.9125 | 0.9055 | 0.9147 | -0.0022 |

## exact_myeloid_manual

- Risk group: `exact_overlap`
- Dataset family: `cross_tissue_immune`
- Compartment: `myeloid`
- Label field: `Manually_curated_celltype`
- H5AD: `outputs/scgpt_embedding_pilot/myeloid_stratified_donor_label_5000.h5ad`
- Risk evidence: corpus_scgpt_cross_tissue_immune_component

| Feature layer | Random | Donor-heldout | Tissue-heldout | Random - tissue |
| --- | ---: | ---: | ---: | ---: |
| geneformer_v1_embedding | 0.8283 | 0.7964 | 0.8127 | 0.0156 |
| hvg1000_expression | 0.8847 | 0.8599 | 0.8654 | 0.0193 |
| label_prior | 0.2370 | 0.2373 | 0.3072 | -0.0702 |
| scgpt_cp_embedding | 0.4513 | 0.4402 | 0.3989 | 0.0524 |
| uce_33l_embedding | 0.8866 | 0.8572 | 0.8661 | 0.0205 |

## exact_t_innate_manual

- Risk group: `exact_overlap`
- Dataset family: `cross_tissue_immune`
- Compartment: `t_innate`
- Label field: `Manually_curated_celltype`
- H5AD: `outputs/scgpt_embedding_pilot/t_innate_stratified_donor_label_5000.h5ad`
- Risk evidence: corpus_scgpt_cross_tissue_immune_component

| Feature layer | Random | Donor-heldout | Tissue-heldout | Random - tissue |
| --- | ---: | ---: | ---: | ---: |
| hvg1000_expression | 0.7618 | 0.7376 | 0.7312 | 0.0306 |
| label_prior | 0.0635 | 0.0644 | 0.0185 | 0.0450 |
| scgpt_cp_embedding | 0.1897 | 0.1898 | 0.1836 | 0.0061 |

## exact_tabula_sapiens_skin_celltype

- Risk group: `exact_overlap`
- Dataset family: `tabula_sapiens`
- Compartment: `tabula_sapiens_skin`
- Label field: `cell_type`
- H5AD: `outputs/tabula_sapiens_extension/tabula_skin_stratified_tissue_label_5000.h5ad`
- Risk evidence: corpus_scgpt_tabula_sapiens_component

| Feature layer | Random | Donor-heldout | Tissue-heldout | Random - tissue |
| --- | ---: | ---: | ---: | ---: |
| geneformer_v1_embedding | 0.7664 | 0.7198 | 0.7473 | 0.0191 |
| hvg1000_expression | 0.8063 | 0.7439 | 0.7858 | 0.0205 |
| label_prior | 0.1018 | 0.0675 | 0.0634 | 0.0384 |
| scgpt_cp_embedding | 0.3774 | 0.3218 | 0.3334 | 0.0440 |
| uce_33l_embedding | 0.8115 | 0.7440 | 0.7567 | 0.0548 |
| uce_4l_embedding | 0.8130 | 0.7556 | 0.7872 | 0.0258 |

## lowrisk_skin_epithelial_celltype

- Risk group: `screened_low_risk`
- Dataset family: `skin_epithelial`
- Compartment: `skin_epithelial_control`
- Label field: `cell_type`
- H5AD: `outputs/nonoverlap_control_candidates/skin_epithelial_stratified_tissue_label_5000.h5ad`
- Risk evidence: no current possible/exact corpus overlap call; passed control-design screen

| Feature layer | Random | Donor-heldout | Tissue-heldout | Random - tissue |
| --- | ---: | ---: | ---: | ---: |
| hvg1000_expression | 0.8103 | 0.7433 | 0.7320 | 0.0783 |
| label_prior | 0.4461 | 0.4037 | 0.5008 | -0.0547 |
| scgpt_cp_embedding | 0.4472 | 0.3706 | 0.4149 | 0.0323 |

## exact_tabula_sapiens_endothelium_warning

- Risk group: `exact_overlap`
- Dataset family: `tabula_sapiens`
- Compartment: `tabula_sapiens_endothelium_warning`
- Label field: `cell_type`
- H5AD: `outputs/phase2_expansion/exact_tabula_endothelium/tabula_endothelium_stratified_tissue_label_6000.h5ad`
- Risk evidence: corpus_scgpt_tabula_sapiens_component; retained as label-prior warning task, not model-positive evidence

| Feature layer | Random | Donor-heldout | Tissue-heldout | Random - tissue |
| --- | ---: | ---: | ---: | ---: |
| hvg1000_expression | 0.6687 | 0.5654 | 0.4992 | 0.1695 |
| label_prior | 0.4107 | 0.4743 | 0.4017 | 0.0090 |
| scgpt_cp_embedding | 0.2136 | 0.1936 | 0.2047 | 0.0089 |

## lowrisk_plasma_b_gi_secondary_control

- Risk group: `screened_low_risk`
- Dataset family: `plasma_b_gi`
- Compartment: `plasma_b_gi_secondary_control`
- Label field: `cell_type`
- H5AD: `outputs/phase2_expansion/controls/plasma_b_lowrisk/plasma_b_lowrisk.h5ad`
- Risk evidence: backup low-risk control; expression-stable but disease mixture and label-prior shift keep it secondary

| Feature layer | Random | Donor-heldout | Tissue-heldout | Random - tissue |
| --- | ---: | ---: | ---: | ---: |
| hvg1000_expression | 0.9453 | 0.9278 | 0.9485 | -0.0032 |
| label_prior | 0.7653 | 0.6985 | 0.6650 | 0.1003 |

## exact_gse84133_pancreas_donor_buffer

- Risk group: `exact_overlap`
- Dataset family: `gse84133_pancreas`
- Compartment: `gse84133_pancreas_donor_buffer`
- Label field: `cell_type`
- H5AD: `outputs/gse84133_pilot/gse84133_human_pancreas.h5ad`
- Risk evidence: exact GEO overlap with curated Geneformer pancreas-overlap corpus note; retained as third-atlas donor/sample-heldout buffer, not a flagship positive result

| Feature layer | Random | Donor-heldout | Tissue-heldout | Random - tissue |
| --- | ---: | ---: | ---: | ---: |
| hvg1000_expression | 0.9906 | 0.9785 | 0.9785 | 0.0121 |
| label_prior | 0.2979 | 0.1933 | 0.1933 | 0.1046 |
