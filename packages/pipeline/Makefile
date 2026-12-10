.PHONY: sync test lint run-example

sync:
	uv sync

test:
	uv run python -m pytest tests -q --cov=universal_brain_flow --cov-fail-under=80

lint:
	uv run ruff check src tests

run-example:
	uv run ubflow pipeline --config examples/pipeline.yaml \
		--dataset $(or $(DATASET),/path/to/recording_raw.fif)
