# AGENTS.md — packages/contract

`universal_brain_contract` — shared neural-data types for UBX. `uv` project, `src/` layout, numpy-only. The single source of truth for what flows between adapters, engine and pipeline — keep it dependency-free and stable; everything else depends on it, it depends on nothing.

## Commands

```bash
uv sync
uv run pytest     # tests/ at package root
uv run ruff check .
```

Python ==3.15.2 (`.python-version` + `requires-python`); ruff clean; pytest via `uv run`. No coverage gate (types package — `scripts/check.sh` runs ruff + pytest only).

## Layout

| Path                                       | What                                                       |
| ------------------------------------------ | ---------------------------------------------------------- |
| `src/universal_brain_contract/__init__.py` | `StreamChunk`, `Event` dataclasses + conventions docstring |
| `src/universal_brain_contract/buffer.py`   | `RingBuffer` — bounded thread-safe chunk FIFO              |
| `tests/test_contract.py`                   | dataclass validation + buffer eviction tests               |

## Conventions

- **Never fabricate missing metadata** — `None`/empty means unknown; `StreamChunk.validate()` reports problems, callers decide fatality.
- `data` is always `(channels, samples)` float32; timestamps are seconds on the source clock (`None` = no timing).
- `RingBuffer` eviction order is fixed: time-based → sample-cap → chunk-count. `newest()` is non-consuming by design (adapters' `read()` semantics).
- Adding a field to `StreamChunk`/`Event` is a contract change — bump nothing, keep defaults so old producers stay valid; document in the module docstring conventions list.
- No I/O, no engine/pipeline imports — this package must stay importable standalone (adapters install it alone).
