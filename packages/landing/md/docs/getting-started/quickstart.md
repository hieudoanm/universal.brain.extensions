---
order: 2
---

# Quickstart

Part of **Universal Brain Extensions** — open-source tools extending Meta's
[Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/).

## Launch the app

```bash
./scripts/setup.sh
pnpm tauri dev
```

The Rust shell spawns the Python engine automatically — the status bar shows
worker health (`starting` → `ready`).

## First project

1. **Create a project** — name it and pick a root folder. Projects are plain
   directories; all engine artifacts live under the project root.
2. **Import a recording** — drop an MNE-readable file (`.fif`, `.edf`, `.bdf`,
   `.set`…) into the project. `datasets.import_file` copies it into the
   project's `datasets/` area.
3. **Inspect** — `datasets.inspect` reads metadata; `datasets.preview` returns a
   downsampled `.npy` snippet the frontend renders as a trace.
4. **Pick a model** — `models.catalogue` lists available sizes; download one
   with `models.download` (progress streams as `models.download.progress`
   events).
5. **Run inference** — `models.inference` scores windows of the recording;
   progress arrives as `models.inference.progress` events.
6. **Experiment** — `experiments.run` trains a classifier on the embeddings
   (logistic regression by default, block split); results list under
   `experiments.list`.
7. **Benchmark / report** — `benchmarks.run` evaluates device × task × model
   combinations; `reports.export` writes a markdown/HTML report from a run
   record.

Every step above is one JSONL method call — see
[Engine methods](../api-reference/engine-methods.md) for parameters.
