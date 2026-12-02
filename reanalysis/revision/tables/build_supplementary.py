"""Builds Supplementary_Tables_S1-S6.xlsx (one sheet per table part, first sheet Contents) and tsv/<sheet>.tsv."""
import build_S1
import build_S2
import build_S3
import build_S4
import build_S5
import build_S6
from common import OUT, log_sheets, write_tsv, write_workbook

GROUPS = [("S1", "Record-matching validation and training-record status", build_S1), ("S2", "Matched cohorts", build_S2),
          ("S3", "Factorial experiment of the expression baseline and input truncation", build_S3), ("S4", "Training size and classifier", build_S4),
          ("S5", "Batch integration and perturbation prediction", build_S5),
          ("S6", "Reference experiments, with the lung references embedded by the four encoders", build_S6)]


def main():
    sheets = []
    for tag, title, mod in GROUPS:
        ss = mod.build()
        log_sheets(tag, ss)
        for s in ss:
            write_tsv(s)
        sheets += ss
    extra = [
        "Table S1: " + GROUPS[0][1] + ". Table S2: " + GROUPS[1][1] + ". Table S3: " + GROUPS[2][1] + ". Table S4: " + GROUPS[3][1] + ". Table S5: " +
        GROUPS[4][1] + ". Table S6: " + GROUPS[5][1] + ".",
        "Every sheet: row 1 title, row 3 column headers with units in square brackets, data, then a Notes block with definitions and the data source.",
        "Percentages and percentage points are rounded to two decimals, scores to three (differences of perturbation scores and near-zero adjusted "
        "differences to four), counts are integers. Empty cells: quantity not defined or not computed for that row.",
        "Analyses added after results had been seen (post hoc) are named in the notes of the sheets concerned: the 5,000-gene, 50-PC expression baseline "
        "in the training-size and classifier analyses and wherever it is compared (S2a, S2b, S4a to S4d); the embedding-PC control (S3g); the input "
        "truncation (S3h, S3i); the lung redraws and larger panels (S6h, S6i).",
        f"Lung reference experiments: S6e to S6i use the {build_S6._QD}-donor query of the reference experiment; S6j to S6l use the "
        f"{build_S6._G1D}-donor matched lung cohort ({build_S6._G1C:,} cells) as query, with the same five reference panels.",
        "Every number is read from the stored results of the analyses; the analysis behind each table is named under it (Data source).",
    ]
    write_workbook(OUT / "Supplementary_Tables_S1-S6.xlsx", sheets, "Supplementary Tables S1 to S6: contents", extra)
    print("sheets:", len(sheets), "rows:", sum(len(s.df) for s in sheets))


if __name__ == "__main__":
    main()
