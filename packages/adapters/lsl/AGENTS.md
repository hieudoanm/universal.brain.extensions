# AGENTS.md — packages/adapters/lsl

`universal_brain_lsl` — Lab Streaming Layer acquisition adapter. `uv` project, `src/` layout. Resolves any LSL stream into a `(channels, samples)` float32 ring buffer (`LslSource`).

## Commands

```bash
uv sync                 # install into .venv (pulls pylsl + numpy)
uv run pytest           # tests — pylsl is faked, no LSL stream needed
uv run ruff check .     # lint — must stay clean
```

## Conventions

- Public surface is `LslSource` in `source.py` — `start()` / `stop()` / `read(n, timeout)` / `read_chunk(n, timeout)` / `sfreq` / `n_channels` / `channel_names`, `state`/`last_error`, context-manager support. Keep the interface identical across all `packages/adapters/*` sources — consumers (pipeline, future BCI package) rely on it.
- Buffering is `universal_brain_contract.RingBuffer` (time-based eviction when timestamps exist, else sample/chunk caps) — don't reimplement chunk lists. `read()` is non-consuming; `read_chunk()` returns a `StreamChunk`.
- Data layout is always `(channels, samples)` float32; `pull_chunk` returns `(samples, channels)` — transpose on push. Buffer capped at `max_buffer_s` seconds; `read()` returns the _newest_ window.
- Stream resolution is first-match on `pylsl.resolve_streams(name=, type=)`; `start()` raises `RuntimeError` when nothing matches within `resolve_timeout`.
- Python >= 3.12; ruff clean; pytest via `uv run`. CI/check.sh enforces `--cov-fail-under=80`.
