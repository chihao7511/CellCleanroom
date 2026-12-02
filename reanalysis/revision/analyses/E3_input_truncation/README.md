# E3 — expression baseline on counts masked to each encoder's per-cell input (POST HOC)

Reviewer item R2.3 (gene coverage). Protocol: `PROTOCOL.md` (sha256 448ff308abe360c73b64a511167b950e7cd4d2282ea352c7d711e1757c83953b, frozen 2026-11-30 before any masked fit). Deviations: `AMENDMENTS.md` (deviation 1: the mask share gate was evaluated a second time with a correctly rounding float parser after a parser defect in the gate code; all nine masks pass on the second evaluation; no masked fit existed when this was decided). Status: `STATUS.json` (COMPLETE; 9 masks, 36 gate units, 144 main units, 0 failures). Receipt: `RECEIPT.json`. This README was written by the coordinating lead after the executing agent was interrupted by a usage limit; the analysis and tables are the agent's, unchanged.

## What was done
For each cohort (blood 64 donors / 64,000 cells; skin 17 / 34,000; lung 27 / 27,000) and each model family (Geneformer V1; scGPT CP; UCE, one mask for both depths), a cell × gene mask marks the genes that reached the model input in the stored production run (Geneformer: tokens of the rank-value encoding, ≤ 2,048; scGPT: the 511-gene random sample of the stored run, replayed, not redrawn; UCE: genes drawn at least once among the 1,024 sampled draws, replayed). The expression baseline was refitted on counts with all other genes set to zero, in two configurations: P (published: log1p CP10K, 1,000 raw-variance genes, standardized, logistic regression) and S (second baseline: 5,000 genes, standardized, 50 PCs, standardized, logistic regression); primary variant computes library size, gene selection, scaling and PCA on the masked counts; sensitivity variant takes library size from unmasked counts. Gate: all-ones masks reproduce E2's stored predictions exactly.

## Result (fine labels, macro recall, percentage points; `results/tables/MAIN_NUMBERS.tsv`)
| Cohort | Model | Median count share in input | Baseline change when masked (P / S) | Encoder minus unmasked (S) | Encoder minus masked (S) |
|---|---|---|---|---|---|
| Blood | Geneformer | 92% | −1.9 / −2.1 | −20.3 | −18.2 |
| Blood | scGPT | 34% | −29.6 / −24.4 | −26.6 | −2.2 |
| Blood | UCE 4 / 33 | 66% | −13.4 / −11.3 | −10.9 / −8.9 | +0.5 / +2.4 |
| Skin | Geneformer | 95% | −0.6 / −0.4 | −12.0 | −11.6 |
| Skin | scGPT | 39% | −22.3 / −10.0 | −11.6 | −1.6 |
| Skin | UCE 4 / 33 | 70% | −8.1 / −2.9 | −4.3 / −6.1 | −1.4 / −3.2 |
| Lung | Geneformer | 96% | +0.3 / −0.5 | −8.7 | −8.2 |
| Lung | scGPT | 40% | −23.8 / −9.9 | −6.4 | +3.5 |
| Lung | UCE 4 / 33 | 69% | −6.4 / −1.8 | +0.4 / −0.5 | +2.2 / +1.3 |

Reading: scGPT's distance to the expression baseline is largely accounted for by input truncation (the baseline restricted to scGPT's 511 genes per cell falls to scGPT's level or below); Geneformer's is not (its input holds 92–96% of counts and its distance is unchanged); UCE is level with or slightly above the baseline restricted to its input. Claim ceiling: genes are removed from the baseline, not given to the encoders; the masked baseline still receives exact counts of the retained genes.

## Lead recheck
`../lead_recheck/lead_recheck_e3.py` (own pipeline; shares only the stored mask file), blood, scGPT mask, primary variant: macro recall P 0.3133 and S 0.5074 against the table's 0.312 and 0.508 (4 threads vs the protocol's single thread; differences of this size are the solver/thread noise documented in E1/E2). Median count share in the mask 0.3375, as in E2.
