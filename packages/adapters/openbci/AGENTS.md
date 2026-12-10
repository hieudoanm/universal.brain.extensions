# AGENTS.md — packages/adapters/openbci

`universal_brain_openbci` — OpenBCI acquisition adapter. `uv` project,
`src/` layout. Named board presets over BrainFlow (`OpenBCISource`
subclasses `universal_brain_brainflow.BrainflowSource`).

## Commands

```bash
uv sync                 # install into .venv (pulls brainflow adapter + brainflow)
uv run pytest           # tests — board mapping + CLI, no hardware needed
uv run ruff check .     # lint — must stay clean
ubci-list               # print supported board names + BrainFlow ids
```

## Conventions

- Public surface is `OpenBCISource` + `BOARDS` in `source.py`, plus the
  `ubci-list` console script (`cli.py`). Keep the `Source` interface
  identical to the other adapters — it is inherited, don't reimplement
  streaming here.
- `BOARDS` maps board names → `brainflow.board_shim.BoardIds` values.
  Adding a board = one dict entry (+ a test assertion in
  `tests/test_source.py`).
- All connection/streaming kwargs pass through to `BrainflowSource`
  unchanged — board-specific param knowledge stays in BrainFlow's docs,
  not here.
- Depends on `universal-brain-adapter-brainflow` via editable path source
  (`../brainflow`) — keep `tool.uv.sources` in sync if the path moves.
- Python >= 3.12; ruff clean; pytest via `uv run`. CI/check.sh enforces
  `--cov-fail-under=80`.
