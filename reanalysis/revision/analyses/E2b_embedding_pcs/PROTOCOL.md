# Workstream E2b — 50 principal components of the encoder embeddings (symmetric counterpart of E2 factor "representation")

Status: POST HOC. Decided by the lead after seeing the E2 result that handing the classifier 50 principal
components instead of standardized genes raises fine-label macro recall of the expression baseline in blood.
E2 varied only the expression side. This supplement applies the identical reduction to the four stored encoder
embeddings so that the representation factor is evaluated on both sides. Reviewer items: R2.6, R2.3.

Fixed before any fit:

1. Cohorts, cells, labels, donor folds: the frozen blood (64,000 cells / 64 donors, AIFI_L3), skin (34,000 / 17,
   Cell_type_granular_v2) and lung (27,000 / 27, fine_label) cohorts; assignments and stored embeddings exactly as
   read by E1/E2 (verified jobs; cell order checked against the assignments). No forward pass, no stored file changed.
2. Representations: for each of Geneformer V1-10M, scGPT CP, UCE 4-layer, UCE 33-layer: stored L2 embedding ->
   training-fold StandardScaler -> PCA(n_components=50, svd_solver="full") fitted on the training fold -> training-fold
   StandardScaler -> classifier. This is E2's `Ps` applied to the embedding.
3. Classifier: unchanged probe (LogisticRegression, C=1, class_weight="balanced", L2, lbfgs, tol=1e-4, max_iter=1000,
   random_state=0). No tuning. One fit per cohort x encoder x donor fold; fine labels only.
4. Endpoints: fine-label macro recall averaged per test donor (primary) and accuracy, all-query scope.
5. Comparisons (paired by donor; 95 % percentile interval of 5,000 donor resamples, seed 20261129):
   (a) encoder-PC minus the stored full-embedding probe of the same encoder;
   (b) encoder-PC minus E2 expression cell (log1p_cp10k, R1000, Ps);
   (c) encoder-PC minus E2 expression cell (log1p_cp10k, R5000, Ps);
   (d) best-of-two per encoder is NOT taken; both encoder variants are reported against every expression cell above
       and against the published expression cell (log1p_cp10k, R1000, G).
6. Scoring gate: the per-donor scoring function used here must reproduce, from the stored predictions, the stored
   fine-label macro recall of the published expression cell and of the four full-embedding probes in every cohort
   (to 0.01 point) before any new number is read.
7. Nothing is excluded. Non-converged fits are kept and flagged.
8. Resources: at most 6 pinned CPUs. Outputs only under claude_v1/E2b_embedding_pcs/.
