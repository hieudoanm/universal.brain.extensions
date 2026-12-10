# AGENTS.md — packages/engine

`universal_brain_engine` — the Python scientific engine. `uv` project, `src/` layout, consumed only through the stdio JSONL worker (`python -m universal_brain_engine.worker`) spawned by `packages/desktop/src-tauri`. Never add an HTTP server or ports.

## Commands

```bash
uv sync                 # install into .venv
uv run pytest           # tests (tests/ at package root)
uv run ruff check .     # lint — must stay clean
uv run python -m universal_brain_engine.worker
```

## Conventions

- Public surface is the `METHODS` table in `worker.py` — new engine capabilities are new `api.*`/`datasets.*`/`models.*`/`experiments.*`/ `benchmarks.*`/`analytics.*` methods, not new entry points. The frontend calls them via `engineCall(method, params)`; keep names stable.
- One request = one thread (`worker.handle_line`); handlers must be thread-safe and report progress via `emit(job_id, ...)`. Long work (downloads, inference) emits progress events, not blocking sleeps.
- Large numeric data never crosses the protocol as JSON — write `.npy` artefacts and return paths/meta (see `models/inference.py`, `analytics/embeddings.py`).
- `datasets/recordings.py` is the only file-parser boundary (MNE raw + NIfTI/CIFTI via nibabel). New formats go there, behind `_is_supported`.
- `models/stream.py` is the online path: `StreamWindower` (sliding windows over `universal_brain_contract.StreamChunk`) + `infer_chunk` (chunk → `mne.io.RawArray` → processor → encoder, with latency breakdown). File-only modalities (fmri/fnirs) are rejected — the UB `Processor` needs a path or `BaseRaw`, never an ndarray.
- Tests use tmp dirs as project roots; `list_recordings` only scans `recordings/` + `datasets/` subdirs. MNE crops are sample-inclusive. `label_source="index"` yields unique-per-window labels → use `split="block"`, not `"random"`.
- Python ==3.15.2 (pinned in `requires-python`); ruff clean; pytest via `uv run`. CI enforces `--cov-fail-under=80` — keep new modules tested.
