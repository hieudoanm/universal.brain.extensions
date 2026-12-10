# AGENTS.md — packages/pipeline

`universal_brain_flow` — headless scientific SDK + `ubflow` CLI. `uv`
project, `src/` layout, **thin orchestration over `universal_brain_engine`**
(`packages/engine`, a path dependency). Every stage calls an already-tested
engine function — never re-implement algorithms here; if the engine lacks a
capability, add it there (new `METHODS` entry) and call it.

## Commands

```bash
uv sync                 # install into .venv (pulls engine path-dep + torch stack)
uv run pytest           # tests — tests/ at package root
uv run ruff check .     # lint — must stay clean
uv run ubflow --help    # CLI
make test / make lint   # same gates via Makefile
```

Python ==3.15.2 (`.python-version` + `requires-python`); CI enforces
`--cov-fail-under=80` — keep new modules tested.

## Layout

| Path                                   | What                                                                                           |
| -------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `src/universal_brain_flow/dataset.py`  | `Dataset` — `open()` → `info`/`validation`/`sha256`, `valid`                                   |
| `src/universal_brain_flow/pipeline.py` | `Pipeline` stage runner, `STAGES`, `CUSTOM_STAGES`, `register_stage`, `load_record`, `compare` |
| `src/universal_brain_flow/cli.py`      | `ubflow` argparse CLI — one `_cmd_*` per group                                                 |
| `examples/pipeline.yaml`               | example stage config                                                                           |
| `tests/`                               | pytest — embed stage is stubbed (needs a UB checkpoint)                                        |

## Conventions

- **Stage contract**: a stage is `{"name": ..., "params": {...}}`. Built-ins
  live in `_run_stage` (`pipeline.py`); custom stages register via
  `register_stage(name, fn)` where `fn(ctx_with_params) -> dict`. Return
  values must be JSON-serialisable — they land verbatim in `experiment.json`.
- **Context dict** threaded through `Pipeline.run`: `dataset` (Dataset),
  `data_path` (str; `preprocess` rewrites it to the new `.fif`),
  `pooled_path` (str|None; `features`/`embed` set it — analysis and
  `experiment` stages read it unless `params["embedding"]` overrides),
  `out_dir` (Path). Custom stages may mutate `data_path`/`pooled_path`.
- **New built-in stage** = add name to `STAGES`, a branch in `_run_stage`,
  params in the `ubflow pipeline` flag list (`_pipeline_params`), docs in
  `packages/landing/md/docs/pipeline/sdk.md` + `cli.md`, a test.
- **Record format**: `run()` always writes `<out_dir>/experiment.json`
  (`id, created_at, status, error, duration_s, dataset{…sha256…}, stages[],
out_dir, versions`) — on success _and_ failure (exception re-raised after
  writing). `load_record`/`compare` are the only readers; keep the schema
  stable, add fields don't rename.
- **CLI**: argparse groups `dataset|preprocess|analysis|experiment|export|
pipeline`; JSON to stdout via `_print`, exit 0 ok / 1 invalid-or-failed /
  2 usage. `pipeline --config` YAML keys: `dataset`, `stages`, `out_dir`.
- **Heavy deps stay in engine**: pipeline imports engine modules directly
  (same process, no worker/JSONL) — that's the point of the path dep.
  `universal-brain` checkpoint download happens inside `models.inference`
  on first `embed` run.
- Tests stub `embed`/network paths; use tmp dirs for `out_dir`.
