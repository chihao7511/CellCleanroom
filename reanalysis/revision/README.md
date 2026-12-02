# Revision analyses (Advanced Science, 2026)

Code for the analyses of the revised manuscript "Study Provenance and Evaluation Sensitivity in Single-Cell Foundation Model Benchmarks". The analyses of the seven annotation tasks of the first version remain in `reanalysis/v8`; everything added or rerun for the revision is here. Every number in the figures and tables of the revised manuscript is produced by these scripts from public data; the plotted values are also provided in the Source Data file of the article.

## Layout

| Folder | What it does | Manuscript |
|---|---|---|
| `analyses/A_provenance_validation` | Record matching against the documented training inventories of UCE, scCello and Geneformer; listed, later and undetermined studies; cutoff grid. `scripts/matcher_frozen` is the matching code exactly as hashed before validation. | Section 2.1; Figure 2A–D; Table S1a,b,d |
| `analyses/F_cell_level_coverage` | Share of deposited rows of each listed study in the UCE and scCello corpora; training-record status of every evaluated dataset. | Section 2.1; Figure 2E,F; Table 2; Table S1c |
| `analyses/earlier/group_overlap_v1`, `analyses/earlier/fig38_retained_v1` | Donor-by-group occupancy and retained group folds of the seven annotation tasks. | Section 2.2; Figure 3A; Table 3 |
| `tables/investigate_reversals.py` | Majority-class baseline, sign reversals and their donor-weighted re-estimation. | Section 2.2; Figure 3C–E |
| `analyses/D_lung_encoders` | Lung cohort (HLCA study Banovich_Kropski_2020): counts, embeddings of the four encoders, annotation. | Section 2.3; Figure 4 |
| `analyses/E1_scale_readout`, `analyses/E1b_expression_r5000ps` | Training-size curves, classifiers (logistic regression, MLP, kNN) and the 5,000-gene baseline on the three matched cohorts. | Sections 2.3, 2.5; Figure 4B–G, 6F,G; Table S2, S4 |
| `analyses/earlier/hiha_common_readback_v1` | Coarser label levels of the blood cohort. | Figure 4E; Table S2 |
| `analyses/E2_expression_factorial` | Full factorial experiment of the expression baseline (32 configurations) and vocabulary restriction. | Section 2.4; Figure 5, 6C; Table S3a–f |
| `analyses/E2b_embedding_pcs` | Encoder embeddings reduced to 50 principal components. | Section 2.5; Figure 6E; Table S3g |
| `analyses/E3_input_truncation` | Expression baselines masked, cell by cell, to the genes that reached each encoder's input. | Section 2.5; Figure 6A,B; Table S3h,i |
| `analyses/C1_integration`, `analyses/C1b_integration_lung` | scIB metrics, Harmony and scVI on the three matched cohorts; donor subsets; aggregation rules. | Section 2.6; Figure 7A–C, S1; Table S5a,b |
| `analyses/C2_perturbation` | Linear perturbation-prediction framework with gene embeddings (K562, RPE1, activation screen). | Section 2.6; Figure 7D,E; Table S5c |
| `analyses/earlier/reference_extension_v1`, `analyses/earlier/indonesia_*` | Blood reference experiment: AIDA v2 and OneK1K at three sizes and two label compositions; Indonesian reference. | Section 2.7; Figure 8A,B; Table S6a–d |
| `analyses/B_reference_screen`, `analyses/B2_lung_reference_transfer` | Screen for a solid tissue with five comparable references; five HLCA lung references, redrawn and larger panels. | Section 2.7; Figure 8C,D,F–H; Table S6e–i |
| `analyses/G1_reference_encoders` | The five lung reference panels embedded with the four encoders and compared with the expression baselines. | Section 2.7; Figure 8E; Table S6j–l |
| `recomputation/` | Independent recomputation of key results from stored predictions. | Statistical Analysis |
| `figures/` | Figures 2–8, Figure S1 and the Table of Contents graphic (`figstyle3.py` is the shared style). | Figures |
| `tables/` | Main Tables 1–3, Supplementary Tables S1–S6 and the Source Data workbook. | Tables |

Each analysis folder holds its scripts and, where one was written, a `README.md`, a `PROTOCOL.md` fixed before model fitting, its SHA-256 record (`PROTOCOL.sha256.json`) and `AMENDMENTS.md` listing every later change with its date and reason.

## Paths and environments

The analyses ran on a Linux server; absolute paths of that environment have been replaced in the scripts by `/path/to/cellcleanroom_work` (analysis root) and `/path/to/local_workspace`; set them to your own locations before running. `PROTOCOL.md`, `PROTOCOL.sha256.json` and `scripts/matcher_frozen` are kept byte-identical to the hashed versions so that the recorded digests can be checked, and therefore still contain the original paths.

Main software: Python 3.10–3.11 (scikit-learn 1.5.2 and 1.6.1, NumPy, SciPy, pandas, Scanpy 1.11.5, scib-metrics 0.5.8, scvi-tools 1.4.2, harmonypy 0.0.10, PyTorch for embedding extraction), R 4.5.3 and matplotlib 3.11.2 for figures. Model checkpoints: Geneformer V1-10M, scGPT continual-pretrained release (CP), UCE 4-layer and 33-layer, each used without fine-tuning; versions and exact files are given in the Experimental Section of the article. Exact package versions of each analysis are recorded in its README or protocol.

## Data

All input data are public. CELLxGENE dataset identifiers and versions, GEO accessions and repository DOIs of every dataset are listed in the Experimental Section of the article ("Datasets and Cohorts", "Reference Experiments"). Expression matrices and model weights are not redistributed here.

## License

Apache-2.0, as for the rest of this repository. Third-party datasets and model checkpoints keep their original terms.
