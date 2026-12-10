# AGENTS.md — packages/adapters/brainflow

`universal_brain_brainflow` — BrainFlow acquisition adapter. `uv` project, `src/` layout. Streams any BrainFlow-supported board into a `(channels, samples)` float32 ring buffer (`BrainflowSource`).

## Commands

```bash
uv sync                 # install into .venv (pulls brainflow + numpy)
uv run pytest           # tests — BoardShim is faked, no hardware needed
uv run ruff check .     # lint — must stay clean
```

## Conventions

- Public surface is `BrainflowSource` in `source.py` — `start()` / `stop()` / `read(n, timeout)` / `read_chunk(n, timeout)` / `sfreq` / `n_channels` / `channel_names`, `state`/`last_error`, context-manager support. Keep the interface identical across all `packages/adapters/*` sources — consumers (pipeline, future BCI package) rely on it.
- Buffering is `universal_brain_contract.RingBuffer` (time-based eviction when timestamps exist, else sample/chunk caps) — don't reimplement chunk lists. `read()` is non-consuming; `read_chunk()` returns a `StreamChunk`.
- Data layout is always `(channels, samples)` float32; buffers are capped at `buffer_s` seconds. `read()` returns the _newest_ window.
- Board access goes through `brainflow.board_shim.BoardShim` only — `get_board_data` (pop semantics) in the pump thread, never `get_current_board_data` (peek) or samples will duplicate.
- Hardware params (`serial_port`, `mac_address`, `ip_*`) pass through to `BrainFlowInputParams` unchanged — no board-specific logic here; that lives in `adapters/openbci`.
- Python >= 3.12; ruff clean; pytest via `uv run`. CI/check.sh enforces `--cov-fail-under=80`.
