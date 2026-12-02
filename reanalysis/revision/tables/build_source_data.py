"""Source_Data.xlsx - one sheet per figure panel, built from figures_v1/final/source_data/*.tsv.

Numbers are written exactly as stored (not rounded). Internal codes in text cells are replaced by neutral names;
the mapping is text only. The Contents sheet lists what each panel shows and what each column is.
"""
import json
import re

import numpy as np
import pandas as pd

import build_S3
import build_S4
import build_S5
import build_S6
from common import (COHORT, ENC, EXPR_5K, EXPR_PUB, GSEL, INPUT, LEVEL_ROLE, LOGS, NORM, OUT, SD, SD_DROP, cfg_name, rel, tsv)

SCRIPT = "scripts/build_source_data.py"

# ----------------------------------------------------------------------------- analysis behind each panel, in words (shown to readers; no paths)
_SRC = {
    "2A": "record-matching validation of the training inventories", "2B": "record-matching validation of the training inventories",
    "2C": "record-matching validation of the training inventories", "2D": "record-matching validation of the training inventories (324 record pairs of the earlier analysis)",
    "2E": "cell-level coverage analysis of the training corpora", "2F": "cell-level coverage analysis of the training corpora",
    **{k: "the seven annotation tasks" for k in ("3A", "3B", "3C", "3D", "3E")},
    **{k: "matched-cohort annotation benchmark under donor holdout" for k in ("4A", "4B", "4C", "4D", "4D_labels", "4E")},
    "4F": "matched-cohort annotation benchmark, training-size analysis", "4G": "matched-cohort annotation benchmark, training-size analysis",
    **{k: "factorial experiment of the expression baseline" for k in ("5A", "5B", "5C", "5D", "5E", "5E_units")},
    "6A": "gene coverage of the model vocabularies and inputs in the matched cohorts", "6B": "input-truncation analysis",
    "6C": "expression baseline restricted to the genes of each model vocabulary", "6D": "Geneformer final and penultimate layer comparison",
    "6E": "embedding-PC control", "6E_donors": "embedding-PC control", "6F": "matched-cohort annotation benchmark, classifier analysis",
    "6G": "matched-cohort annotation benchmark, classifier analysis", "6G_expression_alone": "matched-cohort annotation benchmark, classifier analysis",
    "7A": "batch-integration benchmark", "7B": "batch-integration benchmark", "7B_rank": "batch-integration benchmark and matched-cohort annotation benchmark",
    "7C": "batch-integration benchmark", "7D": "perturbation-prediction benchmark", "7E": "perturbation-prediction benchmark",
    "8A": "blood two-reference experiment (AIDA v2 and OneK1K)", "8B": "blood two-reference experiment (AIDA v2 and OneK1K)",
    "8C": "lung reference experiment", "8D": "lung reference experiment", "8E": "lung references embedded by the four encoders",
    "8F": "lung reference experiment, with redrawn and larger panels", "8G": "lung reference experiment", "8H": "lung reference experiment",
    "S1A": "batch-integration benchmark", "S1B": "batch-integration benchmark", "S1C": "batch-integration benchmark",
}
INTERVAL_SOURCE = {"derived/e2b_expression_pc_contrasts.tsv": "computed for this figure from the per-donor values, with the donor resampling of the embedding-PC control"}

# ----------------------------------------------------------------------------- what each panel shows (text)
PANEL = {
    "2A": "Best match score of each listed study, as histograms per inventory, record and inventory form (identifiers hidden), with the later studies scoring above 0.",
    "2B": "Listed studies called 'possible' or better at the default cutoffs under ten conditions, with Wilson 95% intervals, and later studies called.",
    "2C": "Share of listed and of later studies called 'possible' or better as the possible-call cutoff moves, with the reference lines of the panel.",
    "2D": "Calls of the 324 record pairs of the dataset–inventory audit under 62 settings of the possible-call and likely-call cutoffs, by class of pair.",
    "2E": "Share of the deposited rows of each listed dataset that is in the training corpus (UCE, scCello), with median and quartiles.",
    "2F": "Deposited rows of each listed study kept in the corpus or lost by cause, ranked by the share kept, and the pooled share over datasets.",
    "3A": "Cells per donor and recorded group in the seven annotation tasks, with the share of scored cells whose donor also contributes training cells.",
    "3B": "Accuracy of the published expression baseline under random split, donor holdout and group holdout, per repeat or fold and mean.",
    "3C": "Random-split minus group-holdout accuracy of the 23 comparisons before and after subtracting the majority-class baseline, and the number of sign reversals by minimum size.",
    "3D": "The 11 sign reversals re-estimated with donors weighted equally, before and after the subtraction, with 95% intervals.",
    "3E": "Random-split minus group-holdout difference in accuracy against the same difference in macro recall, before and after the subtraction.",
    "4A": "Cells per fine label by rank in the three matched cohorts, with cohort sizes.",
    "4B": "Fine-label macro recall of six representations per test donor, with the mean over donors and its 95% interval.",
    "4C": "Encoder minus each expression baseline at full training size, macro recall and accuracy, with 95% intervals.",
    "4D": "Mean recall of the fine labels by tertile of label frequency (rare, middle, common) for each representation.",
    "4D_labels": "Recall of every fine label, with its tertile and number of cells (the per-label values behind panel 4D).",
    "4E": "Encoder minus the published expression baseline in macro recall at each label level, by number of labels.",
    "4F": "Macro recall by share of training donors, and encoder minus each expression baseline beneath.",
    "4G": "Macro recall by number of cells per training donor, and encoder minus each expression baseline beneath.",
    "5A": "Macro recall of the 32 expression configurations of the factorial experiment in each cohort.",
    "5B": "Main effects of the five two-level factors of the factorial experiment, with 95% intervals.",
    "5C": "Share of the variance between the 32 configuration means attributable to each factor and interaction.",
    "5D": "Macro recall of the 32 configurations and of the four encoders, with counts of configurations against which each encoder is higher, indistinguishable or lower.",
    "5E": "Mean recall of the fine labels by tertile of label frequency for standardized genes and for 50 PCs, over the 16 configurations of each input.",
    "5E_units": "Mean recall of the fine labels by tertile for each of the 32 configurations (the individual points of panel 5E).",
    "6A": "Per-cell share of counts in the model vocabulary and in the model input: summary statistics of the distributions drawn.",
    "6B": "Encoder minus the expression baseline, unmasked and masked cell by cell to the genes that reached the encoder's input (input truncation).",
    "6C": "Macro recall of the published expression baseline restricted to the genes of each model vocabulary, minus the baseline on all genes.",
    "6D": "Geneformer final against penultimate layer: macro recall per test donor and mean over donors.",
    "6E": "Macro recall with all features and with their first 50 principal components, encoders and expression baselines: means and paired differences.",
    "6E_donors": "Per-donor values of panel 6E.",
    "6F": "Encoder minus each expression baseline under logistic regression and a multilayer perceptron, with 95% intervals.",
    "6G": "Encoder minus expression under nearest-neighbour voting, for three inputs of the expression baseline, three k and two votes.",
    "6G_expression_alone": "Macro recall of the expression input itself under each nearest-neighbour setting of panel 6G.",
    "7A": "Batch-correction score against bio-conservation score for each representation, uncorrected and after Harmony.",
    "7B": "Integration Total score of each representation on all cells and in each of 20 donor subsets.",
    "7B_rank": "Rank of the four encoders by annotation macro recall and by integration Total score, with the Spearman correlation.",
    "7C": "Integration Total score under the primary and four alternative aggregation rules, with the rank within each rule.",
    "7D": "Perturbation prediction within a cell line: reduction of L2 error relative to the mean baseline, with 95% intervals.",
    "7E": "Perturbation prediction across cell lines: reduction of L2 error relative to the mean baseline, with 95% intervals.",
    "8A": "Blood, two references: accuracy by reference size and the AIDA minus OneK1K difference under original and matched composition.",
    "8B": "Blood: contribution of each query label to the change of the difference between references from original to matched composition.",
    "8C": f"Lung, five reference panels: accuracy and macro recall under original and matched composition ({build_S6._QD}-donor query).",
    "8D": f"Lung: difference between the two references of each pair, original and matched composition, with 95% intervals ({build_S6._QD}-donor query).",
    "8E": "Lung: encoder minus expression baseline for a classifier trained on each of the five reference panels; the query is the matched lung cohort "
          f"({build_S6._G1D} donors, {build_S6._G1C:,} cells), not the {build_S6._QD}-donor query of panels C, D and F to H.",
    "8F": f"Lung: spread across the five references with the primary panels, 20 redrawn panels and larger panels ({build_S6._QD}-donor query).",
    "8G": f"Lung: recall of each of the eight query labels for a classifier trained on each reference panel ({build_S6._QD}-donor query).",
    "8H": f"Lung: cells per label in the reference panels (original and matched composition) and in the {build_S6._QD}-donor query.",
    "S1A": "Blood: every integration metric and the three aggregates for 11 representations (primary batch and label variables, all cells).",
    "S1B": "Skin: every integration metric and the three aggregates for 11 representations (primary batch and label variables, all cells).",
    "S1C": "Lung: every integration metric and the three aggregates for 11 representations (primary batch and label variables, all cells).",
}
_P5K = "includes the 5,000-gene, 50-PC expression baseline, chosen after the factorial experiment had been seen"
POSTHOC = {
    "2F": "uses tables added after the first coverage run (largest cause of loss per study)",
    "4B": _P5K, "4C": "includes differences from the 5,000-gene, 50-PC baseline, chosen after the factorial experiment had been seen",
    "4D": _P5K, "4D_labels": _P5K, "4F": _P5K, "4G": _P5K,
    "5A": "the column named_baseline marks the configuration later used as the 5,000-gene, 50-PC baseline",
    "6B": "input truncation: masked expression baselines added after the encoder results and the factorial experiment had been seen",
    "6E": "embedding-PC control, added after the factorial result had been seen", "6E_donors": "as panel 6E",
    "6F": "includes differences from the 5,000-gene, 50-PC baseline, chosen after the factorial experiment had been seen",
    "6G": _P5K, "6G_expression_alone": _P5K,
    "8F": "the redrawn and the larger panels were added after the primary lung results had been seen; the primary panels are not post hoc",
}

# ----------------------------------------------------------------------------- column descriptions (text)
# C: columns with one meaning wherever they occur; CP: (panel, column) for columns whose meaning depends on the panel.
# Every column of every file must be described by one of the two; there is no generic fallback.
C = {
    "model": "model whose training inventory, vocabulary or input is meant", "record": "record used for the query study (publication record or GEO series record)",
    "inventory": "form of the inventory (as published, or after identifier lookup)", "identifiers": "identifiers shown or hidden", "row_label": "label of the condition as drawn",
    "score_bin_left": "left edge of the score bin [score]", "score_bin_right": "right edge of the score bin [score]",
    "listed_studies": "listed studies in the facet [n]", "percent_of_listed_studies": "listed studies of the facet in the bin [%]",
    "strip_text": "later studies scoring above 0 in the facet, as text (formerly printed in the strip)", "later_studies": "later studies in the facet [n]",
    "later_above_0": "later studies with a best match score above 0 [n]", "highest_later_score": "highest best match score of a later study [score]",
    "listed_called": "listed studies called [n]", "listed_total": "listed studies with this record [n]", "percent_called": "listed studies called [%]",
    "wilson_lo_pct": "Wilson 95% interval, lower [%] (drawn)", "wilson_hi_pct": "Wilson 95% interval, upper [%] (drawn)",
    "bootstrap_lo_pct": "bootstrap 95% interval, lower [%] (not drawn)", "bootstrap_hi_pct": "bootstrap 95% interval, upper [%] (not drawn)",
    "later_called": "later studies called [n]", "later_total": "later studies with this record [n]",
    "cutoff": "possible-call cutoff [score]", "listed_called_pct": "listed studies called at this cutoff [%]", "later_called_pct": "later studies called at this cutoff [%]",
    "default_call": "call under the default cutoffs","possible": "possible-call cutoff [score]", "likely": "likely-call cutoff [score]", "call": "call under this setting",
    "n_pairs": "record pairs [n]", "pair_class": "class of record pair", "dataset_id": "CELLxGENE dataset identifier",
    "percent_of_deposited_rows_in_corpus": "rows of the dataset in the corpus / rows deposited in the release [%]",
    "beyond_axis": "value above 100%, drawn as a triangle at the top of the axis", "median": "median over datasets [%]", "q1": "first quartile over datasets [%]",
    "q3": "third quartile over datasets [%]", "rank": "rank of the study by share of its deposited rows in the corpus (1 = highest)", "family_id": "study identifier of the coverage analysis",
    "in_corpus_pct": "deposited rows of the study in the corpus [%]",
    "remainder_after_documented_filters_pct": "deposited rows not in the corpus and not explained by the documented filters [%]",
    "other_assays_pct": "primary rows from assays other than 10x, not kept (scCello only) [%]", "non_primary_rows_pct": "rows flagged as non-primary [%]",
    "largest_loss": "largest cause of loss for the study", "pooled_in_corpus_pct": "share of deposited rows in the corpus, pooled over the listed datasets joined to the release [%] (horizontal line)",
    "pooled_datasets": "listed datasets joined to the release [n]",
    "task": "annotation task", "task_label": "task name as drawn", "donor_index": "index of the donor", "group_index": "index of the recorded group",
    "filled_pairs": "donor-group pairs with at least one cell [n]",
    "scored_cells_from_training_donors": "scored cells whose donor also contributes training cells [n]",
    "percent_scored_from_training_donors": "scored cells whose donor also contributes training cells [% of scored cells]",
    "split_label": "split as drawn", "repeat_or_fold": "repeat (random split) or held-out donor or group (fold)",
    "accuracy_pct": "accuracy of the published expression baseline in the repeat or fold [%]", "mean_accuracy_pct": "mean accuracy over repeats or folds [%]",
    "method": "representation", "method_label": "representation as drawn",
    "unadjusted_pp": "accuracy, random split minus group holdout [percentage points]",
    "majority_class_baseline_pp": "the same difference for the majority-class baseline [percentage points]",
    "baseline_subtracted_pp": "accuracy difference minus the majority-class baseline difference [percentage points]",
    "sign_reversed_flagged": "sign of the difference reverses after the subtraction (shaded row)",
    "minimum_absolute_difference_pp": "both the unadjusted and the subtracted difference exceed this size in absolute value [percentage points]",
    "sign_reversals": "sign reversals [n]", "comparisons": "comparisons [n]", "affected_tasks": "tasks with at least one such reversal",
    "unadjusted_lo": "unadjusted difference, 95% interval lower [percentage points]", "unadjusted_hi": "unadjusted difference, 95% interval upper [percentage points]",
    "unadjusted_interval_excludes_zero": "interval of the unadjusted difference excludes 0",
    "baseline_subtracted_lo": "baseline-subtracted difference, 95% interval lower [percentage points]",
    "baseline_subtracted_hi": "baseline-subtracted difference, 95% interval upper [percentage points]",
    "baseline_subtracted_interval_excludes_zero": "interval of the baseline-subtracted difference excludes 0",
    "opposite_signs_kept": "unadjusted and subtracted estimates keep opposite signs with donors weighted equally",
    "intervals_on_opposite_sides_of_zero_flagged": "both intervals exclude 0 and lie on opposite sides of 0 (shaded row)",
    "identical_before_and_after": "unadjusted and baseline-subtracted estimates are identical (the majority-class baseline predicts one label in every fold of both splits)",
    "panel": "row block: unadjusted, or majority-class baseline subtracted",
    "accuracy_difference_pp": "accuracy, random split minus group holdout [percentage points]",
    "macro_recall_difference_pp": "macro recall, random split minus group holdout [percentage points]",
    "opposite_signs_shaded_quadrant": "the two differences have opposite signs (point in a shaded quadrant)", "labelled": "point labelled in the figure",
    "cohort": "matched cohort (blood, skin, lung)", "label_rank": "rank of the fine label by number of cells (1 = most cells)", "donors_in_cohort": "donors in the cohort [n]",
    "cells_in_cohort": "cells in the cohort [n]", "fine_labels_in_cohort": "fine labels in the cohort [n]", "representation": "representation",
    "donor_id": "test donor (empty in rows of the mean)", "macro_recall_pct": "fine-label macro recall [%]",
    "ci_low_pct": "95% interval lower [%]", "ci_high_pct": "95% interval upper [%]",
    "encoder": "encoder", "minus": "expression baseline subtracted", "endpoint": "macro recall or accuracy", "difference_pp": "difference [percentage points]",
    "ci_low_pp": "95% interval lower [percentage points]", "ci_high_pp": "95% interval upper [percentage points]", "interval_excludes_0": "95% interval excludes 0",
    "tertile": "tertile of label frequency (rare, middle, common)", "labels_in_tertile": "labels in the tertile [n]", "cells_in_tertile": "cells in the tertile [n]",
    "mean_label_recall_pct": "mean recall of the labels of the tertile [%]", "min_label_recall_pct": "lowest label recall in the tertile [%]",
    "max_label_recall_pct": "highest label recall in the tertile [%]",
    "fine_label": "fine label", "recall_pct": "recall of the label, cells pooled over the test folds [%]",
    "label_level": "label level", "labels_at_level": "labels at the level [n]",
    "low_high_meaning": "what the columns low and high give: range over the random orders of training subsets, or 95% interval",
    "log_transform": "log transform (none or log1p)", "library_size_scaling": "library-size scaling (none or CP10K)",
    "variance_criterion": "genes ranked by variance of raw counts or of log-normalized values", "number_of_genes": "genes selected [n]",
    "input_representation": "input to the classifier (standardized genes or 50 PCs)", "macro_recall_percent": "fine-label macro recall [%]",
    "named_baseline": "named expression baseline (published, or 5,000 genes + 50 PCs); empty for the other configurations",
    "factor": "factor", "contrast": "levels compared", "main_effect_points": "main effect, averaged over the other factors [percentage points of macro recall]",
    "term": "factor or interaction", "share_percent": "share of the variance between the 32 configuration means [%]",
    "share_ci_low": "share, 95% interval lower [%]", "share_ci_high": "share, 95% interval upper [%]",
    "name": "expression configuration (normalization; gene selection; input) or encoder",
    "configurations_higher": "configurations against which the encoder is higher (95% interval above 0) [n]",
    "configurations_includes_0": "configurations against which the 95% interval includes 0 [n]",
    "configurations_lower": "configurations against which the encoder is lower (95% interval below 0) [n]",
    "mean_of_16_configurations_percent": "mean recall of the labels of the tertile, averaged over the 16 configurations of this input [%]",
    "min_percent": "lowest of the 16 configurations [%]", "max_percent": "highest of the 16 configurations [%]", "n_configurations": "configurations [n]",
    "normalization": "normalization", "gene_selection": "gene selection", "mean_label_recall_percent": "mean recall of the labels of the tertile [%]",
    "quantity": "share of counts in the model vocabulary, or share of counts in the model input",
    "median_pct": "median over cells [%]", "q25_pct": "25th percentile over cells [%]", "q75_pct": "75th percentile over cells [%]",
    "density_drawn_from_pct": "lower end of the drawn density (0.5th percentile) [%]", "density_drawn_to_pct": "upper end of the drawn density (maximum) [%]",
    "p2_5_pct": "2.5th percentile over cells [%]", "p97_5_pct": "97.5th percentile over cells [%]", "min_pct": "minimum over cells [%]", "max_pct": "maximum over cells [%]",
    "per_cell_file": "result file with the per-cell values",
    "configuration": "expression baseline masked and compared (published; or 5,000 genes, 50 PCs)",
    "mask": "input mask: genes that reached the input of this model in each cell (UCE: one mask for both depths)",
    "test_donors": "test donors [n]",
    "minus_unmasked_pp": "encoder minus the unmasked baseline, fine-label macro recall [percentage points]",
    "minus_unmasked_ci_low_pp": "encoder minus unmasked baseline, 95% interval lower [percentage points]",
    "minus_unmasked_ci_high_pp": "encoder minus unmasked baseline, 95% interval upper [percentage points]",
    "minus_unmasked_interval_excludes_0": "interval of encoder minus unmasked baseline excludes 0",
    "minus_masked_pp": "encoder minus the baseline masked to the encoder's input, fine-label macro recall [percentage points]",
    "minus_masked_ci_low_pp": "encoder minus masked baseline, 95% interval lower [percentage points]",
    "minus_masked_ci_high_pp": "encoder minus masked baseline, 95% interval upper [percentage points]",
    "minus_masked_interval_excludes_0": "interval of encoder minus masked baseline excludes 0",
    "unmasked_baseline_pct": "macro recall of the unmasked baseline [%]", "masked_baseline_pct": "macro recall of the masked baseline [%]",
    "encoder_pct": "macro recall of the encoder [%]", "library_size": "counts from which the library size of the masked baseline is computed",
    "reading": "reading of the comparison by the rule fixed in the protocol",
    "vocabulary": "genes kept: one model vocabulary (UCE: one for both depths), or the genes in all four vocabularies",
    "genes": "genes kept [n]", "genes_all": "genes in the count matrix [n]",
    "change_pp": "restricted minus all genes, macro recall [percentage points]", "change_ci_low_pp": "95% interval lower [percentage points]",
    "change_ci_high_pp": "95% interval upper [percentage points]", "change_interval_excludes_0": "95% interval excludes 0",
    "restricted_macro_recall_pct": "macro recall of the published baseline on the kept genes [%]",
    "all_genes_macro_recall_pct": "macro recall of the published baseline on all genes [%]",
    "final_layer_pct": "macro recall, final layer [%]", "penultimate_layer_pct": "macro recall, penultimate layer [%]",
    "final_ci_low_pct": "final layer, 95% interval lower [%]", "final_ci_high_pct": "final layer, 95% interval upper [%]",
    "penultimate_ci_low_pct": "penultimate layer, 95% interval lower [%]", "penultimate_ci_high_pct": "penultimate layer, 95% interval upper [%]",
    "mean_all_features_pct": "mean macro recall over donors with all features [%]", "mean_50_pcs_pct": "mean macro recall over donors with the first 50 PCs [%]",
    "donors_higher_with_50_pcs": "donors with a higher value with 50 PCs [n]", "interval_source": "origin of the 95% interval",
    "all_features_pct": "macro recall with all features [%]", "first_50_pcs_pct": "macro recall with the first 50 PCs [%]",
    "classifier": "classifier", "variant": "classifier setting", "expression_input": "input given to the expression baseline",
    "k": "neighbours k [n]", "vote": "majority or class-balanced vote",
    "beyond_color_limit": "difference beyond the colour limits (-30 to +30 points), drawn in the end colour",
    "expression_alone_macro_recall_pct": "macro recall of the expression input alone [%]",
    "batch_key": "batch variable", "label_key": "label level used for the conservation metrics", "after_harmony": "representation after Harmony",
    "batch_correction_score": "batch-correction score [0-1]", "bio_conservation_score": "bio-conservation score [0-1]", "total_score": "Total score [0-1]",
    "total_all_cells": "Total score on all cells [0-1]", "subset_min": "lowest Total over the 20 donor subsets [0-1]", "subset_max": "highest Total over the 20 donor subsets [0-1]",
    "subset_median": "median Total over the 20 donor subsets [0-1]",
    "subsets_above_expression_pca": "donor subsets in which the Total is higher than that of uncorrected expression PCA [n]", "n_subsets": "donor subsets [n]",
    "annotation_fine_macro_recall_percent": "fine-label macro recall in the annotation benchmark [%]",
    "rank_annotation_among_4": "rank among the four encoders by annotation macro recall (1 = highest)",
    "integration_total": "integration Total score on all cells [0-1]", "rank_integration_among_4": "rank among the four encoders by integration Total (1 = highest)",
    "spearman_rho_n4": "Spearman correlation of the two rankings (four encoders)",
    "aggregation_rule": "aggregation rule", "column_label": "column heading of the aggregation rule in the figure",
    "rank_within_column": "rank among the 11 representations under this rule (1 = highest)",
    "evaluation": "cell line, or direction of transfer between cell lines", "split": "perturbation split",
    "n_test_perturbations": "test perturbations [n]", "arm": "gene embedding or comparator",
    "l2_reduction_percent": "reduction of L2 error relative to the mean baseline [%]",
    "label_vs_mean_baseline": "better, worse, or interval includes 0, relative to the mean baseline",
    "drawn_as": "how the row is drawn: interval marker, one of five sub-rows (random embeddings), or pointer beyond the axis",
    "subpanel": "part of the panel: accuracy, or difference AIDA minus OneK1K", "reference_size_cells": "training cells of the reference [n]",
    "composition": "label composition of the reference (original or matched)", "unit": "unit of the column value",
    "query_donors": "query donors [n]", "query_cells": "query cells scored [n]",
    "label_name": "label name", "contribution_to_change_matched_minus_original_pp": "contribution of the label to the change, matched minus original [percentage points]",
    "query_cells_of_label": "query cells of the label [n]",
    "statistic": "accuracy (query donors weighted equally) or macro recall", "label_origin": "labels of the reference: curated, or transferred from the atlas core",
    "value_percent": "score [%]", "reference_first": "first reference study", "reference_second": "second reference study",
    "difference_first_minus_second_pp": "first minus second reference [percentage points]",
    "order_differs_between_compositions": "order of the pair differs between original and matched composition (shaded row)",
    "arm_minus": "expression baseline subtracted", "drawn": "row drawn in the figure (otherwise in the source data only)",
    "encoder_value_pct": "score of the encoder [%]", "expression_value_pct": "score of the expression baseline [%]",
    "ci95_low_pp": "95% interval lower [percentage points]", "ci95_high_pp": "95% interval upper [percentage points]",
    "status": "encoder higher, interval includes 0, or encoder lower",
    "series": "panels: primary, one redraw, mean of the redraws, or larger panels", "draw": "panel draw: primary, number of the redraw, mean of 20 redraws, or larger panels",
    "spread_pp": "spread across the five references, highest minus lowest [percentage points]", "recall_percent": "recall of the label [%]",
    "column": "reference panel (original composition), the matched panels, or the query", "group": "row group: uncorrected representations and scVI, or after Harmony",
    "order_within_group": "row order within the group (by Total, highest first)",
    "Batch": "batch-correction score, mean of the five batch metrics [0-1]", "Bio": "bio-conservation score, mean of the five conservation metrics [0-1]",
    "Total": "Total score, 0.4 Batch + 0.6 Bio [0-1]",
}
for _k, (_nm, _grp) in build_S5.METRIC.items():
    C.setdefault(_k, f"{_nm} [0-1]")
    C.setdefault(_k + "__area_position", f"{_nm}: position between the column minimum and maximum within the cohort, drawn as circle area [0-1]")
for _i in range(1, 21):
    C[f"subset_{_i:02d}"] = f"Total in donor subset {_i} [0-1]"

_F4 = {"row": "plot row: macro recall, or encoder minus expression",
       "minus": "expression baseline subtracted (difference rows; empty in macro-recall rows)",
       "value": "macro recall [%] (macro-recall rows) or difference [percentage points] (difference rows)",
       "low": "lower end of the bar, in the unit of value (meaning in low_high_meaning)", "high": "upper end of the bar, in the unit of value (meaning in low_high_meaning)"}
CP = {
    **{("2C", "kind"): "row type: tested cutoff of the threshold grid, step curve from the per-study scores (value holds until the next row), or vertical reference line"},
    ("2E", "model"): "inventory (UCE or scCello)",
    ("2F", "part"): "row type: one study, or the pooled share over datasets (horizontal line)", ("2F", "model"): "inventory (UCE or scCello)",
    ("3A", "cells"): "cells of the donor in the group [n]", ("3A", "donors"): "donors in the task [n]", ("3A", "groups"): "recorded groups in the task [n]",
    ("3A", "scored_cells"): "scored cells in the retained group folds of the task [n]",
    ("3B", "split"): "split: random split, donor holdout or group holdout", ("3B", "n"): "repeats or folds of the split [n]",
    ("3C", "part"): "row type: one comparison as drawn, or one count of sign reversals by minimum size (key line)",
    ("3D", "donors"): "donors of the task [n]",
    **{("3D", c): C[c] + " (donors weighted equally)" for c in ("unadjusted_pp", "baseline_subtracted_pp")},
    ("4A", "cells"): "cells of the fine label [n]",
    ("4B", "kind"): "row type: one test donor, or mean over donors", ("4B", "ci_low_pct"): "95% interval of the mean, lower [%] (rows of the mean)",
    ("4B", "ci_high_pct"): "95% interval of the mean, upper [%] (rows of the mean)",
    ("4D_labels", "cells"): "cells of the fine label [n]",
    ("4E", "difference_pp"): "encoder minus the published baseline, macro recall [percentage points]",
    **{("4F", c): v for c, v in _F4.items()}, ("4F", "size"): "share of training donors used", ("4F", "size_value"): "share of training donors used, as a number",
    **{("4G", c): v for c, v in _F4.items()}, ("4G", "size"): "cells per training donor (or full)", ("4G", "size_value"): "cells per training donor, as a number (for full, the cells per donor of the full training set)",
    ("5B", "ci_low"): "95% interval lower [percentage points]", ("5B", "ci_high"): "95% interval upper [percentage points]",
    ("5D", "kind"): "row type: encoder, expression configuration, or range of the 32 configurations",
    ("5D", "macro_recall_percent"): "fine-label macro recall [%]; in the range row, highest minus lowest configuration [percentage points]",
    ("5D", "ci_low"): "95% interval lower [%]", ("5D", "ci_high"): "95% interval upper [%]",
    ("6A", "cells"): "cells of the cohort [n]",
    ("6D", "kind"): "row type: one test donor, or mean over donors (Geneformer)",
    ("6E", "donors"): "test donors [n]", ("6E", "difference_pp"): "50 PCs minus all features, macro recall [percentage points]",
    ("6F", "difference_pp"): "encoder minus expression baseline, macro recall [percentage points]",
    ("6G", "difference_pp"): "encoder minus expression baseline under the same setting, macro recall [percentage points]",
    ("7D", "ci_low"): "95% interval lower [%]", ("7D", "ci_high"): "95% interval upper [%]",
    ("7E", "ci_low"): "95% interval lower [%]", ("7E", "ci_high"): "95% interval upper [%]",
    ("8A", "reference"): "reference (AIDA v2 or OneK1K), or the difference between them",
    ("8A", "value"): "accuracy [%] or difference AIDA minus OneK1K [percentage points]; unit in column unit",
    ("8A", "ci95_low"): "95% interval lower, unit of value (difference rows)", ("8A", "ci95_high"): "95% interval upper, unit of value (difference rows)",
    ("8A", "interval_excludes_0"): "95% interval excludes 0 (difference rows)", ("8A", "query_cells"): "query cells scored [n]",
    ("8B", "label"): "Cell Ontology identifier of the query label", ("8B", "query_donors"): "query donors [n]",
    ("8C", "reference"): "reference study", ("8C", "ci95_low"): "95% interval lower [%]", ("8C", "ci95_high"): "95% interval upper [%]",
    ("8D", "ci95_low"): "95% interval lower [percentage points]", ("8D", "ci95_high"): "95% interval upper [percentage points]",
    ("8E", "reference"): "reference study", ("8E", "endpoint"): "macro recall, or accuracy with query donors weighted equally",
    ("8E", "difference_pp"): "encoder minus expression baseline [percentage points]", ("8E", "query_cells"): "query cells scored (matched lung cohort) [n]",
    ("8E", "query_donors"): "query donors (matched lung cohort) [n]",
    ("8F", "ci95_low"): "95% interval lower [percentage points] (primary and larger panels)", ("8F", "ci95_high"): "95% interval upper [percentage points] (primary and larger panels)",
    ("8G", "reference"): "reference study", ("8G", "label"): "query label",
    ("8H", "label"): "label", ("8H", "cells"): "cells of the label [n]",
}


def desc(key: str, col: str) -> str:
    if (key, col) in CP:
        return CP[(key, col)]
    if col in C:
        return C[col]
    raise KeyError(f"no description for column {col!r} of panel {key}")


# ----------------------------------------------------------------------------- neutral names for internal codes (text)
TASK = {"b_cell": "B cell", "myeloid": "Myeloid", "t_innate": "T and innate lymphoid cell", "gse84133_pancreas_donor_buffer": "Pancreas",
        "plasma_b_gi_secondary_control": "Plasma and B cell (gastrointestinal reference)", "tabula_sapiens_skin": "Skin (Tabula Sapiens)",
        "tabula_sapiens_endothelium_warning": "Endothelium (Tabula Sapiens)"}
VAL = {
    "AS_PUBLISHED": "as published", "REGISTRY_RESOLVED": "after identifier lookup in CELLxGENE", "CITATION_RESOLVED": "after citation lookup in Crossref",
    "ids_available": "shown", "ids_masked": "hidden", "PUB": "publication record", "GEO": "GEO series record",
    "non_10x_primary_rows": "primary rows from other assays", "non_primary_rows": "non-primary rows", "tested cutoff (threshold grid)": "tested cutoff",
    **TASK, "counts": "Expression", "geneformer_counts": "Geneformer", "scgpt_cp_counts": "scGPT", "uce_4l_counts": "UCE 4-layer", "uce_33l_counts": "UCE 33-layer",
    "random_cell": "random split", "donor_heldout": "donor holdout", "tissue_heldout": "group holdout",
    "expression": EXPR_PUB, "expression_r5000ps": EXPR_5K, **ENC, **{k: v for k, v in NORM.items()}, **GSEL, **INPUT,
    **{k: f"{v}" for k, v in LEVEL_ROLE.items()}, **build_S5.BATCH, "not_distinguishable": "interval includes 0",
    **{k: v[0] for k, v in build_S5.METRIC.items() if k.startswith("agg_")}, **build_S5.SPLIT,
    "geneformer_v1": "Geneformer", "scgpt_cp": "scGPT", "uce": "UCE (one mask for both depths)",
    "accounts_for_gap": "masking accounts for the gap (encoder below the unmasked baseline, not below the masked one)",
    "accounts_for_part": "masking accounts for part of the gap (baseline lower when masked, encoder still below it)",
    "does_not_account": "masking does not account for the gap (baseline not lower when masked, encoder still below it)",
    "no_deficit_to_explain": "no gap to explain (encoder not below the unmasked baseline)",
    "includes_0": "interval includes 0",
    "Expression P (published baseline, 1,000 genes)": EXPR_PUB, "Expression S (5,000 genes + 50 PCs)": EXPR_5K,
}
CONFIG = {"P": EXPR_PUB, "S": EXPR_5K}
ORIGIN = {"manual": "curated", "transferred": "transferred from the atlas core"}
STATUS_G1 = {"above": "encoder higher", "below": "encoder lower", "includes_0": "interval includes 0"}


def _variant(v):
    clf, setting, k, vote, fam = build_S4._variant(v)
    if clf != "Nearest neighbours":
        return f"{clf}, {setting}"
    inp = {"knn-std": "1,000 standardized genes / standardized embedding", "knn-conv": "50 PCs of 1,000 genes / embedding as stored",
           "knn-pcstd": "50 standardized PCs of 5,000 genes / standardized embedding", "knn-pcraw": "50 PCs of 5,000 genes / embedding as stored"}[fam]
    return f"{clf}, {setting}; inputs: {inp}"


def neutral(panel, col, v):
    if not isinstance(v, str):
        return v
    if col == "interval_source":                           # pointers to result files -> words
        if v in INTERVAL_SOURCE:
            return INTERVAL_SOURCE[v]
        assert re.fullmatch(r"e2b_contrasts_\w+\.tsv", v), v
        return "stored result of the embedding-PC control"
    if col == "variant":
        return _variant(v)
    if col == "affected_tasks":
        return "; ".join(TASK[t] for t in v.split(";"))
    if col == "contrast" and panel == "5B":
        return build_S3._contrast_name(v)
    if col == "name" and "|" in v:
        m = re.fullmatch(r"([^|]+)\|([^|]+)\|(\S+)(?: \((.+)\))?", v)
        return cfg_name(*m.group(1, 2, 3)) + (f" ({m.group(4)})" if m.group(4) else "")
    if col == "configuration":
        return CONFIG[v]
    if col == "label_origin":
        return ORIGIN[v]
    if col == "status" and panel == "8E":
        return STATUS_G1[v]
    if col == "size":
        return re.sub(r"^(\d)of(\d)$", r"\1/\2", v)
    if col == "draw":
        m = re.fullmatch(r"A1a-(\d+)", v)
        if m:
            return f"redraw {int(m.group(1))}"
        return {"primary": "primary panels", "20 draws": "mean of the 20 redraws", "cap2000": "larger panels (at most 2,000 cells per donor)"}[v]
    if col in ("status_basis", "note"):
        v = v.replace("A/cohort_status.tsv", "study-level status from the record-matching validation").replace("F/cohort_coverage.tsv", "cell-level coverage analysis")
        v = v.replace("in B_reference_screen", "in the reference screen")
        v = v.replace("workstream A labels this study STRICT_NEGATIVE for Geneformer", "the record-matching validation used this study as a later study for Geneformer")
        return v.replace("in workstream A", "in the record-matching validation")
    m = re.fullmatch(r"Random embeddings? \((random_d\d+_(?:avg|s\d))\)", v)
    if m:
        return build_S5._arm(m.group(1))
    if col == "label_level" or col == "label_key":
        return LEVEL_ROLE.get(v, v)
    return VAL.get(v, v)


BAD = re.compile(r"\.tsv|\.py\b|\.json|\.csv|\.gz\b|_v1\b|figures_v1|derived/|uce33|uce4\b|uce_4l|uce_33l|scgpt_cp|_counts\b|R5000|R1000|L1000|L5000|\bPs\b|log1p_cp10k|log1p_raw|AIFI_L|__gate|knn-|workstream|ids_masked|REGISTRY_|tissue_heldout|random_cell|agg_total|xline|_warning|_buffer|_control")


def main():
    import xlsxwriter

    files = sorted(SD.glob("Figure*.tsv"), key=lambda p: (p.stem.startswith("FigureS"), p.stem))
    keys = [f.stem.replace("Figure", "") for f in files]
    nopanel = [k for k in keys if k not in PANEL]
    if nopanel:
        raise SystemExit(f"build_source_data.py: no PANEL entry for {nopanel}; add a description before building")
    assert set(PANEL) == set(keys), ("PANEL entries without a file", sorted(set(PANEL) - set(keys)))
    assert set(_SRC) == set(keys), ("data source text missing or without a file", sorted(set(_SRC) ^ set(keys)))
    assert set(POSTHOC) <= set(keys), ("POSTHOC entries without a file", sorted(set(POSTHOC) - set(keys)))
    path = OUT / "Source_Data.xlsx"
    wb = xlsxwriter.Workbook(str(path), {"nan_inf_to_errors": False})
    f_title = wb.add_format({"bold": True, "font_size": 11})
    f_head = wb.add_format({"bold": True, "text_wrap": True, "valign": "top", "bottom": 1})
    f_bold = wb.add_format({"bold": True})
    f_wrap = wb.add_format({"text_wrap": True, "valign": "top"})
    ws0 = wb.add_worksheet("Contents")
    ws0.write(0, 0, "Source data of Figures 2 to 8 and Figure S1: one sheet per panel. Figure 1 is a schematic and has no data.", f_title)
    heads = ["Sheet", "Figure panel", "What the panel shows", "Rows [n]", "Columns [n]", "Columns", "Post hoc content", "Data source"]
    for j, h in enumerate(heads):
        ws0.write(2, j, h, f_head)
    log, r0 = [], 3
    for f in files:
        key = f.stem.replace("Figure", "")
        sheet = "Fig" + key
        d = tsv(f).drop(columns=SD_DROP.get(key, []))            # columns that only point to internal result files
        cd = {c: desc(key, c) for c in d.columns}                 # raises if a column has no description
        for c in d.columns:
            if d[c].dtype == object:
                d[c] = d[c].map(lambda v, c=c: neutral(key, c, v))
                bad = d[c].dropna().astype(str)
                bad = bad[bad.str.contains(BAD)]
                assert bad.empty, (key, c, bad.unique()[:5])
            elif d[c].dtype == bool:
                d[c] = d[c].map({True: "yes", False: "no"})
        ws = wb.add_worksheet(sheet)
        ws.write(0, 0, f"Source data of Figure {key[0] if key[0] != 'S' else 'S1'}, panel {key[1:] if key[0] != 'S' else key[2:]}. {PANEL[key]}", f_title)
        for j, c in enumerate(d.columns):
            ws.write(2, j, c, f_head)
            col = d[c]
            for i, v in enumerate(col.tolist()):
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    continue
                if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                    ws.write_number(3 + i, j, float(v))
                else:
                    ws.write_string(3 + i, j, str(v))
            w = 12 if col.dtype != object else max(10, min(55, int(col.dropna().astype(str).str.len().quantile(0.95)) + 2 if col.notna().any() else 10))
            ws.set_column(j, j, max(w, min(22, len(c) // 2 + 3)))
        ws.set_row(2, 45)
        ws.freeze_panes(3, 0)
        r = 3 + len(d) + 1
        ws.write(r, 0, "Notes", f_bold)
        notes = ["Columns: " + "; ".join(f"{c} = {cd[c]}" for c in d.columns) + ".",
                 "Values are written as stored for the figure (not rounded); coded values in text cells are given as readable names."]
        if key in POSTHOC:
            notes.append("Post hoc content: " + POSTHOC[key] + ".")
        notes.append(f"Data source: results of the {_SRC[key]}; values as plotted in the figure.")
        for k_, line in enumerate(notes):
            ws.write_string(r + 1 + k_, 0, line)
        vals = [sheet, f"Figure {key[0]}{key[1:]}" if key[0] != "S" else f"Figure S1{key[2:]}", PANEL[key], len(d), d.shape[1],
                "; ".join(f"{c} = {cd[c]}" for c in d.columns), POSTHOC.get(key, "none"), _SRC[key][0].upper() + _SRC[key][1:]]
        for j, v in enumerate(vals):
            if isinstance(v, (int, np.integer)):
                ws0.write_number(r0, j, int(v))
            else:
                ws0.write_string(r0, j, str(v))
        r0 += 1
        d.to_csv(OUT / "tsv" / f"SourceData_{sheet}.tsv", sep="\t", index=False)
        log.append(dict(sheet=sheet, title=PANEL[key], rows=len(d), columns=d.shape[1], script=SCRIPT, sources=[rel(f)], post_hoc=key in POSTHOC,
                        duplicated_rows=int(d.duplicated().sum())))
    written = {f"SourceData_{r['sheet']}.tsv" for r in log}
    for old in sorted((OUT / "tsv").glob("SourceData_*.tsv")):      # sheets of panels that no longer exist
        if old.name not in written:
            old.unlink()
            print("removed stale", old.name)
    ws0.freeze_panes(3, 0)
    ws0.set_column(0, 1, 16); ws0.set_column(2, 2, 80); ws0.set_column(3, 4, 10); ws0.set_column(5, 5, 120); ws0.set_column(6, 6, 60); ws0.set_column(7, 7, 55)
    ws0.write(r0 + 1, 0, "Notes", f_bold)
    ws0.write_string(r0 + 2, 0, "Sheets named with a suffix (for example Fig4D_labels) hold the individual points or values behind the panel of the same name.")
    ws0.write_string(r0 + 3, 0, f"Panel 8E uses the matched lung cohort as query ({build_S6._G1D} donors, {build_S6._G1C:,} cells); panels 8C, 8D and 8F to 8H use the "
                     f"{build_S6._QD}-donor query of the lung reference experiment.")
    wb.close()
    (LOGS / "source_data.json").write_text(json.dumps(log, indent=1))
    print("Source_Data.xlsx:", len(log), "sheets")


if __name__ == "__main__":
    main()
