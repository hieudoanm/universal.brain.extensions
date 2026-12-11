---
title: 'Can you reproduce a UBX experiment? Auditing the experiment records'
description:
  'An audit of 28 real exp_*.json records from the study notebooks: data hashes,
  exact split indices, seeds, warnings and versions — plus a determinism probe
  proving identical seeds give identical metrics and splits.'
date: '2026-12-10'
author: 'Hieu Doan'
category: 'methods'
tags: [reproducibility, experiments, provenance, open-science]
order: 14
data_provenance: real
acquisition: file-based
model_execution: actual
scientific_status: methodological
dataset_name: 'UBX engine experiment records (exp_*.json)'
dataset_source: 'local engine output'
dataset_licence: 'n/a'
notebook: 'methods/reproducibility-audit.ipynb'
relatedArticles:
  [
    data-leakage-neuroscience-study,
    live-eeg-streaming-study,
    representational-similarity-study,
  ]
---

# Can you reproduce a UBX experiment? Auditing the experiment records

> **Reproducibility** — re-running an analysis to obtain the same result. **Provenance** — the recorded chain of what data, code and parameters produced an output.

## Abstract

Every `run_experiment` call writes a self-contained `exp_*.json` record. We audit the 28 records produced across this blog's study notebooks and probe the pipeline's determinism directly: two identical-seed runs reproduce metrics _and_ train/test indices exactly, while a different seed changes both. The record captures data hashes, exact split indices, seeds, embargo, grouping evidence, warnings and dependency versions — but not the engine version, hardware, or portable paths.

## Introduction

Reproducibility failures in neuroimaging ML are usually documentation failures: "we used logistic regression" is not a protocol. UBX's answer is the experiment record — a JSON artefact written at run time containing everything needed to audit _how_ a number was produced. This article audits our own usage: the records accumulated across the five modality studies and the streaming study, plus a controlled determinism probe.

## Methods

1. **Inventory**: parse every `work/*/experiment*/experiments/exp_*.json` — study, model, validation, seed, versions, metrics, warnings.
2. **Determinism probe**: re-run `run_experiment` twice on the same iEEG embedding artefact with identical labels/seed → metrics and split indices must match exactly; a third run with `seed=1` shows seed sensitivity. (Probe labels are a deterministic `a/b` pattern — this tests pipeline mechanics, not a scientific claim.)
3. **Gap analysis**: compare record fields against full reproducibility requirements (code version, data hash, hardware, portability).

## Results

**Inventory** — 28 `exp_*.json` records across 7 project roots:

| study               | records | accuracy    | models              |
| ------------------- | ------- | ----------- | ------------------- |
| eeg-sleep-staging   | 3       | 1.000       | logistic_regression |
| fmri-cifti-task     | 6       | 0.000–0.333 | logistic_regression |
| fnirs-motor-imagery | 4       | 0.000–0.500 | logistic_regression |
| ieeg-seizure        | 3       | 1.000       | logistic_regression |
| live-eeg-streaming  | 4       | 0.714       | logistic_regression |
| meg-typing          | 2       | 0.667       | logistic_regression |

Every record carries at least one warning (mostly the single-group notice). **Version drift exists inside the corpus**: early records lack the `python` field — the `versions` block grew after those runs.

**Determinism probe** (iEEG pooled embeddings, 24 windows, alternating probe labels):

```
run A (seed=0): acc=0.500  bal=0.500  f1=0.486
run B (seed=0): acc=0.500  bal=0.500  f1=0.486   <- identical metrics AND identical train/test indices
run C (seed=1): acc=0.333  bal=0.333  f1=0.333   <- seed changes the split, metrics follow
```

`A==B` on metrics _and_ `validation.train_indices`; `A!=C`. The pipeline is deterministic under a fixed seed — and the seed genuinely matters.

## Discussion

**What the record already gets right** — better than most experiment trackers:

- `embedding.sha256` — the exact input bytes are hashed into the record; you can prove _which_ embedding produced _which_ metrics.
- `validation.train_indices`/`test_indices` — the split itself is stored, not just its name; anyone can verify exactly which windows were held out.
- `embargo_windows`, `n_groups`, `grouping`, `temporal_overlap_safe` — the leakage-relevant context from the data-leakage article is part of the record.
- `versions` (python/sklearn/numpy), `seed`, `warnings`, `created_at`, `synthetic` flag.

**What is missing for full reproducibility:**

- **No engine/UBX version.** The record pins sklearn/numpy/python but not `universal_brain_engine` itself — a runner code change would not be detectable from the record.
- **No hardware/runtime env.** BLAS threading and CPU differ across machines; bitwise reproducibility across hosts is untested.
- **Absolute paths.** `project_root`, `embedding_path`, `recording` are machine-local — records are not portable between checkouts.
- **Append-only, unsigned JSON.** Nothing prevents editing a record after the fact; integrity is social, not cryptographic.

**The determinism result is the encouraging part**: identical seed → identical metrics _and_ identical split indices, and flipping the seed moves the metrics — exactly the behaviour a reproducible pipeline should have. The probe runs also demonstrated the record-keeping working: they appear in the inventory as `repro-determinism`, distinguishable from scientific runs.

Practical recommendation for UBX users: treat `exp_*.json` as the unit of reproducibility — commit it alongside the notebook, and quote the record `id` rather than re-typing metrics into a paper.

## Limitations

- **Same-machine determinism only.** The probe reruns on identical hardware/library versions; cross-machine bitwise reproducibility (BLAS threading, CPU dispatch) is untested.
- **Probe labels are synthetic.** The determinism claim covers pipeline mechanics, not any scientific conclusion.
- **Records are append-only JSON.** No database, no signing — a record can be edited; integrity relies on the file staying untouched.
- **n is small.** 28 records from one project; the audit describes this repo's usage, not UBX generally.

## Conclusion

UBX experiment records are unusually complete — data hash, exact split indices, seed, embargo, grouping evidence, warnings and dependency versions — and the pipeline proves deterministic under a fixed seed. The gaps are engine versioning, hardware capture and path portability: enough to reproduce _on this machine_, not yet enough to guarantee it _anywhere_.

## Code and data availability

- Engine: `universal_brain_engine.experiments.runner.run_experiment` — Apache-2.0.
- Notebook: `packages/landing/notebooks/blog/methods/reproducibility-audit.ipynb` (executed; outputs inline). Audit CSV at `work/repro-audit.csv`; probe records under `work/repro-determinism/`.
- Related: [data leakage](/blog/data-leakage-neuroscience-study/) (what the split indices defend against), [live-streaming](/blog/live-eeg-streaming-study/) (records from event-aligned labels), [RSA](/blog/representational-similarity-study/) (a decoder-free complement to classification metrics).

## References

1. Sandve, G. K., et al. (2013). _Ten simple rules for reproducible computational research._ PLOS Comput. Biol. 9(10):e1003285.
2. Munafò, M. R., et al. (2017). _A manifesto for reproducible science._ Nature Human Behaviour 1:0021.

> **Runnable notebook.** `packages/landing/notebooks/blog/methods/reproducibility-audit.ipynb` — requires the `universal-brain-flow` kernel and the `work/` artefacts from the study notebooks.
