---
order: 3
title: Experiments and validation
---

# Experiments and validation

How `experiments.run` turns embeddings into a defensible number — and the
ways a careless setup can inflate it. Everything here is recorded in the
experiment JSON, so a result can be audited after the fact.

## Task and labels

Every model has a fixed task (`classification` or `regression`) declared in
the catalogue; the runner validates labels against it — regression models
reject non-numeric targets with a clear error instead of silently coercing.

Labels come from one of three sources:

- **`events`** (default) — derived from recording annotations/stimulus
  triggers, aligned to windows by `event_policy`.
- **`synthetic`** — `label_source="index"` is a deprecated alias. Synthetic
  labels give each window a unique class, which only exercises the
  machinery; the record is flagged `synthetic: true` with a "smoke test
  only" warning.
- **explicit** — a list/array or path to a `.npy`/text file passed as
  `labels`.

Windows that match no event get `None` and are **dropped honestly** —
`n_dropped` in the record counts them. Nothing is imputed.

## Event alignment policies

Window/event assignment is deterministic and half-open (`[start, end)`):

| `event_policy`     | Rule                                                      |
| ------------------ | --------------------------------------------------------- |
| `majority_overlap` | Label = event covering the largest fraction of the window |
| `onset`            | Label = event containing the window's start time          |
| `overlap`          | Any overlapping event labels the window (first wins)      |
| `nearest`          | Label = temporally nearest event                          |

Boundary convention: an event exactly on a window's right edge belongs to
the next window, never both — the same rule the streaming coordinator uses
for live markers.

## Validation strategies

`validation` selects the split explicitly; unsatisfiable requests **fail
clearly** rather than silently degrading:

| Strategy      | Behaviour                                                          |
| ------------- | ------------------------------------------------------------------ |
| `random`      | Plain random split (windows assumed independent)                   |
| `stratified`  | Random split preserving class balance (classification only)        |
| `group`       | One held-out group (e.g. one subject/session) — needs ≥2 group ids |
| `group_kfold` | GroupKFold; every class must appear in ≥2 groups or it fails       |
| `temporal`    | Block split in time order with an embargo gap                      |

Guarantees and limits:

- **No silent KFold fallback** — when groups are fewer than requested
  folds, CV _reduces_ folds to the group count and records
  `cv.folds`/`requested_folds` plus a warning.
- **Embargo is overlap-aware** — for `temporal`/`block` splits with
  overlapping windows, the embargo must cover `window − hop`; a smaller
  request is rejected with an explanatory error.
- **Groups come from stream metadata** — `subject_id`/`session_id` when the
  source provides them, `"unknown"` otherwise. Recordings without subject
  metadata cannot support genuine group validation.
- The record stores `validation: {requested, strategy, train_indices,
test_indices}` and per-fold `test_indices` — the exact split is
  reproducible from the artefact alone.

## Reading the record

`experiments.run` returns metrics, `task`, `synthetic`, `event_policy`,
`embargo_windows`, `cv` scores, `warnings`, `versions`, `embedding`
(sha256 + model meta) and `recording_info`. Treat `warnings` as part of
the result — synthetic labels, reduced folds and small test sets all land
there.
