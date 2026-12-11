# UBX Blog — Editorial Roadmap & Article Inventory

Start SHA audited: `941193a0c5aaf8c3c376dfe06c14b7a7dd4e8d28` (master, clean tree).
Site: https://hieudoanm.github.io/universal.brain.extensions/blog/

Statuses: `published` · `draft` · `planned` · `needs-validation` · `needs-revision`

Data provenance: `real` · `synthetic` · `simulated` · `mixed`
Model execution: `actual` · `mock` · `simulated` · `none`
Scientific status: `demonstration` · `exploratory` · `validated` · `methodological`

## Series A — Understanding Neural Foundation Models

| #   | Slug                                     | Title                                     | Category | Data                                           | Exec         | Sci. status                                        | Status    |
| --- | ---------------------------------------- | ----------------------------------------- | -------- | ---------------------------------------------- | ------------ | -------------------------------------------------- | --------- |
| 1   | inside-universal-brain-study             | Inside Universal Brain                    | methods  | real (S001R01 EDF)                             | actual xtiny | methodological                                     | published |
| 2   | embedding-space-visualization-study      | Visualising the embedding space           | methods  | mixed (embeddings of synthetic-source studies) | actual       | exploratory                                        | published |
| 3   | representational-similarity-study        | RSA: does mean-pooling preserve geometry? | methods  | mixed                                          | actual       | exploratory                                        | published |
| 4   | temporal-representations-study           | Temporal representations                  | methods  | simulated stream + real EDF                    | actual       | demonstration (reframed to simulated evidence, M5) | published |
| 5   | cross-modal-neural-representations-study | Cross-modal representations               | methods  | mixed (synthetic modalities + real EEG)        | actual       | exploratory                                        | published |

## Series B — Building Neural Data Workflows

| #     | Slug                                                                              | Title                              | Category   | Data                                         | Exec                                         | Sci. status    | Status    |
| ----- | --------------------------------------------------------------------------------- | ---------------------------------- | ---------- | -------------------------------------------- | -------------------------------------------- | -------------- | --------- |
| 6     | universal-brain-extensions                                                        | Announcement                       | platform   | none                                         | none                                         | demonstration  | published |
| 7     | eeg-first-embedding-study                                                         | Real EEG → first embedding         | methods    | real EEGMMIDB S001R01, ODC-By                | actual xtiny                                 | demonstration  | published |
| 8     | live-eeg-streaming-study                                                          | Reliable real-time LSL pipeline    | methods    | simulated LSL                                | actual xtiny                                 | demonstration  | published |
| 9     | one-model-five-modalities-study                                                   | One model, five modalities         | methods    | synthetic .fif per modality                  | actual (processor introspection + inference) | methodological | published |
| 10    | neural-foundation-model-robustness-study                                          | Robustness to imperfect recordings | methods    | real EEGMMIDB + controlled perturbations     | actual                                       | exploratory    | published |
| 11–15 | eeg-sleep / meg-typing / ieeg-seizure / fmri-cifti / fnirs-motor-imagery `-study` | Five modality studies              | modalities | synthetic recordings (generated in-notebook) | actual xtiny                                 | demonstration  | published |

## Series C — Research and Evaluation

| #   | Slug                                         | Title                     | Category | Data                                      | Exec                  | Sci. status                                 | Status    |
| --- | -------------------------------------------- | ------------------------- | -------- | ----------------------------------------- | --------------------- | ------------------------------------------- | --------- |
| 16  | data-leakage-neuroscience-study              | Data leakage              | methods  | synthetic embeddings                      | actual run_experiment | methodological                              | published |
| 17  | reproducibility-audit-study                  | Reproducibility audit     | methods  | real exp records + probe                  | actual                | methodological                              | published |
| 18  | eeg-decoding-bci-study                       | Embeddings → decoding     | methods  | real EEGMMIDB S001–S006 R07, ODC-By       | actual xtiny          | exploratory (temporal claim removed, M3)    | published |
| 19  | embedding-vs-traditional-benchmark-study     | Benchmark vs traditional  | methods  | real EEGMMIDB S001–S006 R07, ODC-By       | actual xtiny+tiny     | exploratory (LOSO scaler leakage fixed, M2) | published |
| 20  | neural-decoder-calibration-uncertainty-study | Calibration & uncertainty | methods  | real EEGMMIDB (reuse benchmark artefacts) | actual                | exploratory                                 | published |

## Notes

- Articles 11–15 (modality studies) use **synthetic recordings generated inside the notebooks** — real UB inference on synthetic input. Correctly labelled `synthetic`/`demonstration`; do not describe as real-data studies.
- `eeg-decoding-bci-study` and `embedding-vs-traditional-benchmark-study` share the same downloaded dataset (`work/eegmmidb/`, gitignored, ODC-By 1.0).
- Notebook execution: all published notebooks were executed via `jupyter nbconvert` with the `universal-brain-flow` kernel (pipeline `.venv`); outputs inline.
- Known implementation dependency: `universal-brain-flow` kernelspec is user-level (`~/Library/Jupyter/kernels/`); points at `packages/pipeline/.venv`. Documented in each notebook footer.

## Phase A audit log (2026-11/12)

- **M0**: audited at `941193a`; two dependency commits (`932c491`, `3ca0788`) landed during the programme — no content conflicts.
- **M2 benchmark**: LOSO scaler leakage fixed — StandardScaler moved inside the sklearn Pipeline (fit on train folds only); notebook re-executed; all reported scores recomputed (bandpower 0.522, variance 0.522, ub_xtiny 0.467, ub_tiny 0.533 mean LOSO with CIs).
- **M3 BCI**: artificial inter-subject timestamps removed; temporal claim dropped rather than simulated; group holdout 0.500 = chance, random 0.304.
- **M4 filtering**: `EegExtractor` applies 0.1–75 Hz FIR + 50/60 Hz notch; the 0.1 Hz highpass needs ~33 s contiguous signal → dropped on every <33 s window (`on_filter_too_long="drop"`); windows <~7 s additionally distort the notch FIR. Documented as a "Preprocessing caveat" in all windowed-inference articles; no parameters changed.
- **M5 temporal**: article retitled "How Universal Brain embeddings respond to simulated temporal changes"; all claims reframed to model responsiveness on synthetic stimulus boundaries; 4 s vs 8 s velocity difference flagged as filter-confounded.
- **Phase B**: provenance schema (`data_provenance`, `acquisition`, `model_execution`, `scientific_status`, `dataset_*`) added to all posts; badges render on index cards, article headers and related links.
- **Phase C**: blog repositioned; TOC (desktop aside + mobile `<details>`), notebook/dataset resource links, prev/next navigation added; 12 base64 images externalised to `public/images/blog/`; canonical/OG/JSON-LD/RSS/sitemap verified.
- **Phase D**: articles 18–20 implemented and executed — see table above; all three published with honest (mostly null/negative) results.
- **Phase E**: `src/lib/blog.validate.test.ts` enforces metadata enums, notebook existence, image paths, related-slug resolution and notebook JSON structure — runs inside `pnpm test`, which CI already executes. No new CI workflow needed; full notebook re-execution stays manual (heavy, gitignored data).
