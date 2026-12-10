---
order: 10
---

# CLI reference

`ubflow` ships as a console script in the `universal_brain_flow` wheel — install it from the [latest release](https://github.com/hieudoanm/universal.brain.extensions/releases/latest) (see [Installation](../getting-started/installation.md)), then:

```bash
ubflow --help
```

## `ubflow dataset`

| Command                   | Output                            | Exit code           |
| ------------------------- | --------------------------------- | ------------------- |
| `dataset inspect <path>`  | engine `inspect` metadata as JSON | 0                   |
| `dataset validate <path>` | engine `validate` report as JSON  | 0 valid / 1 invalid |
| `dataset fetch <name>`    | download a public dataset         | 0                   |
| `dataset fetchers`        | list fetchable dataset names      | 0                   |

## `ubflow preprocess`

```bash
ubflow preprocess rec.fif pre.fif --highpass 0.5 --lowpass 40 --tmax 120
```

`preprocess <path> <out.fif>` with `--lowpass`, `--highpass`, `--resample`, `--tmin`, `--tmax`, `--interpolate-bads` — writes a new `.fif`, input untouched.

## `ubflow analysis`

Run PCA / UMAP / t-SNE / KMeans on an embedding `.npy` (pooled or tokens):

```bash
ubflow analysis pca    emb_mean.npy --components 3 --out ./pca_out
ubflow analysis umap   emb_mean.npy --components 2 --neighbors 15
ubflow analysis tsne   emb_mean.npy --perplexity 30
ubflow analysis cluster emb_mean.npy --clusters 4
```

Shared flags: `--components` (3), `--neighbors` (15), `--min-dist` (0.1), `--perplexity` (30.0), `--clusters` (4), `--seed` (0), `--out` (writes `<method>_coords.npy` + `<method>_result.json`).

## `ubflow experiment`

| Command                                         | Output                                      |
| ----------------------------------------------- | ------------------------------------------- |
| `experiment run --project-root R --embedding E` | run a decoder; prints the run record        |
| `experiment list <project_root>`                | past experiment runs                        |
| `experiment show <dir>`                         | `experiment.json` from a pipeline `out_dir` |
| `experiment compare <dir_a> <dir_b>`            | metric diff between two runs                |

`run` flags: `--model` (`logistic_regression`), `--split` (`block`/`group`/`random`), `--test-size`, `--seed`, `--label-source` (`events`/`synthetic`), `--labels` (list or `.npy`/text path), `--event-policy` (`majority_overlap`/`onset`/`overlap`/`nearest`), `--groups` (comma-separated), `--cv-folds`, `--embargo-windows`, `--validation` (`random`/`stratified`/`group`/`group_kfold`/`temporal`).

## `ubflow export`

```bash
ubflow export --from ./out_a --to ./bundle
```

Copies `.json`/`.npy`/`.csv`/`.md` artifacts from a pipeline `out_dir` into a distributable bundle.

## `ubflow pipeline`

```bash
ubflow pipeline --stages validate,embed --dataset rec.fif --out out/
ubflow pipeline --config examples/pipeline.yaml
```

| Flag               | Default        | Meaning                                            |
| ------------------ | -------------- | -------------------------------------------------- |
| `--config <file>`  | —              | YAML config; see below (overrides the flags below) |
| `--dataset <path>` | —              | recording path (or `dataset` key in config)        |
| `--stages <list>`  | `validate`     | comma-separated stage names                        |
| `--out <dir>`      | `./ubflow_out` | output dir (or `out_dir` in config)                |
| `--model-size`     | —              | embed stage checkpoint size                        |
| `--device`         | —              | embed stage device/modality                        |
| `--duration`       | —              | embed window duration (s)                          |
| `--max-windows`    | —              | embed window cap                                   |
| `--components`     | —              | pca/umap/tsne components                           |
| `--neighbors`      | —              | umap neighbours                                    |
| `--min-dist`       | —              | umap min_dist                                      |
| `--clusters`       | —              | cluster k                                          |
| `--perplexity`     | —              | tsne perplexity                                    |
| `--window-s`       | —              | features window length                             |
| `--model`          | —              | experiment decoder                                 |
| `--split`          | `block`        | experiment split                                   |
| `--seed`           | —              | random seed                                        |

Stage flags only apply to the matching stage and only on the `--stages` path — a YAML config carries its own `params` per stage. `--stages --help` lists the built-in stage names.

On completion the CLI prints a summary and exits `0`; a failed run exits `1`; missing arguments exit `2`.

```json
{ "id": "exp_…", "status": "completed", "duration_s": 12.3, "out_dir": "out/" }
```

## YAML config

```yaml
dataset: /path/to/recording_raw.fif
out_dir: ./ubflow_out
stages:
  - name: validate
  - name: preprocess
    params:
      highpass: 0.5
      lowpass: 40.0
  - name: embed
    params:
      model_size: tiny # xtiny | tiny | small | base
      device: eeg # eeg | meg | ieg | fnirs | fmri
      duration: 8.0
      max_windows: 32
  - name: pca
    params:
      components: 3
  - name: umap
    params:
      components: 2
      n_neighbors: 15
  - name: cluster
    params:
      n_clusters: 4
      seed: 0
  - name: experiment
    params:
      model: logistic_regression
      split: block
      label_source: index
      seed: 0
```

`examples/pipeline.yaml` in the package is a working template — copy it and edit `dataset`/`out_dir`.
