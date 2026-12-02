# Figures 3 and 8 | retained working masters

Start with the two PDFs in `composites/` and the accompanying `LEGENDS.md`. The matching SVGs have live editable text. `panels/` contains a separate PDF and SVG for each submitted letter. The PDF renders in `preview/` are 120 and 300 dpi; separate 120-dpi SVG renders check the editable artwork. Both working composites measure 180 x 250 mm, without scaling the individual panels.

`PANEL_MAP.csv` maps every submitted panel to its revised counterpart, including the specific rows or pairs removed. The baseline is the actual portal submission, not an assumed published version. All 18 original standalone PDF drawing streams were found in the portal PDFs. The portal Figure 3 has different outer padding from its compact master; this does not change the panel identities. Figure 8b-f retain the actual compact master PDF and SVG bytes.

### Interpreting the data

- `source_data/` contains the plotted observations or unrounded summaries, keyed by panel. In Figure 3, the eight manifests are an inventory, not eight independent performance datasets. Site eligibility in 3j and identifier eligibility in 8g have different denominators. Neither is a count of people.
- The occupancy indices resolve to literal source IDs and group names. `context_group_overlap.csv` is a companion check, not a plotted accuracy measure: among scored cells in eligible group holdouts, recorded IDs overlapped training in five entire tasks, in 1,711/6,377 GI cells, and in 0/8,569 pancreatic cells. Ganier was not part of this seven-task check.
- For 8a/c/h the aggregation unit is the fold, not the cell or a donor-balanced bootstrap. The 551 retained folds are split-method records, not 551 independent replicates. `underlying_retained_folds.csv` contains no Ganier results. The five missing Ganier rows in 8a and one missing pair in 8h were suppressed, not assigned zero.
- A dashed line or hatched bar marks archival Ganier metadata, not failed performance. TS skin is retained. No proposed regrouping, baseline fit, encoder result or new independent-person inference is shown.

### Reproduction

Run `python -B build.py` from this package in the original workspace with pandas, NumPy, Matplotlib, PyMuPDF and Pillow. The builder reads the exact figure CSV members of the portal source-data ZIP; it does not execute any prediction or fitting code. Figure 3 uses only the plotting body and helpers from `build_remaining.py`. For Figure 8 the source chain also includes `sync_model_panels_v8.py` (five-model a/c) and `compact_data_figures_v8.py` (submitted physical layout). No older two-method generator is treated as authoritative for 8a/c.

Render the SVGs with `node render_svg.cjs` (module `sharp`, or set `SHARP_MODULE` to its installed location), then run `python -B verify.py`. Changed preview bytes require a fresh visual check; passing numerical checks alone does not carry over the recorded inspection. `SOURCE_BINDINGS.json` identifies the frozen inputs, `SOURCE_DATA_INDEX.csv` the plot tables, and `RENDER_QA.json` the exact checked renders. `COMPLETE.json` binds the deliverable files, excluding itself and the transport ZIP.

This is a scoped draft-figure handoff. No central manuscript, prior figure, source matrix or model result was edited. No human approval, reviewer closure or submission readiness is asserted.
