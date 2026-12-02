# Workstream G1 — reference panels embedded with the four frozen encoders

Status: COMPLETE (2026-11-30). Protocol `PROTOCOL.md`, sha256 aa9f8d6b…1a09, recorded 2026-11-30T03:26:31Z, unchanged.
Additions after the hash are in `AMENDMENTS.md` (reporting code only; written before any fit existed).

## Question

On one fixed set of query cells (workstream-D lung cohort, 27 donors, 19,757 cells with one of 8 labels), does
"pretrained encoder minus expression baseline" change sign, status or rank order when the classifier is trained
on a different reference study? Five references (Misharin 2018, Lafyatis 2019, Teichmann 2019 with manual labels;
Meyer 2021, Schiller 2021 with transferred labels) x two label compositions (native, matched), 1,800 cells and six
donors per panel. Encoders: Geneformer V1-10M, scGPT CP, UCE 4-layer, UCE 33-layer. Expression arms: P (published
baseline, 1,000 raw-variance genes) and S (5,000 genes -> 50 PCs).

## Gates

- Embedding equivalence (G1 encoder runs reproduce workstream-D embeddings of the same cells): PASS, all four models.
- B2 reproduction (expression arm with B2's recipe on B2's panels): PASS_EXACT, 0 predictions differing on all 89,004 B2 query cells.
- Determinism (refit of three units, 1 thread): PASS.
- Fits: 70 units, none failed to converge.
- Independent replay (separate process, from stored predictions): PASS, 120 scores and 160 contrasts, max |difference| 5e-11.
- Lead recheck (`lead_recheck_g1.py`, own code from predictions and query labels): 4 contrasts x 2 endpoints with
  intervals reproduce the tables to 4 decimals.

## Answer (plain statement fixed in PROTOCOL section 8)

The reference changes the direction of an encoder-versus-expression comparison. Against arm P, direction changes
(opposite signs, both intervals excluding 0) occur in 16 reference pairs for macro recall and 7 for donor-equal
accuracy (against S: 16 and 8), of 80 pairs per endpoint.

Macro recall, native composition, encoder minus P:

| Encoder | Misharin 2018 | Lafyatis 2019 | Teichmann 2019 | Meyer 2021 (T) | Schiller 2021 (T) |
|---|---|---|---|---|---|
| Geneformer | +0.037 above | -0.036 below | -0.044 below | -0.004 n.d. | -0.069 below |
| scGPT | +0.025 above | -0.026 below | -0.041 below | -0.006 n.d. | -0.030 below |
| UCE-4L | +0.075 above | +0.030 above | -0.005 n.d. | +0.007 above | +0.003 n.d. |
| UCE-33L | +0.080 above | +0.024 above | -0.035 below | +0.009 above | +0.006 n.d. |

Geneformer and scGPT are above P with the Misharin reference and below it with three of the other four. UCE-4L
is not below P under native-composition macro recall with any reference (below with Teichmann 2019 in matched). Donor-equal accuracy places the encoders lower throughout (Geneformer and
scGPT below P in 4 of 5 references in native and 5 of 5 in matched composition). Rank order of the six
representations differs between every pair of references in at least one endpoint; Kendall-distance sums 44-56 of 150.

Full tables: `results/SUMMARY_TABLES.md`; machine-readable: `results/tables/`.

## How to pick up

Everything is complete; nothing needs to be resumed. To rebuild the summary from the tables:
`python scripts/08_summary_tables.py`. Receipt: `python scripts/07_finalize.py` (writes `RECEIPT_<utc>.json`, `RECEIPT.json`).
Local mirror of small files: `bash scripts/sync_local.sh` (run from the mirror's `scripts/`).
