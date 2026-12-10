---
order: 5
---

# Engine protocol

The Rust shell spawns
`uv run --project packages/engine python -m universal_brain_engine.worker` and
speaks **newline-delimited JSON** over stdio.

## Messages

Request (webview → engine, via the `engine_call` Tauri command):

```json
{
  "id": 1,
  "method": "datasets.list_recordings",
  "params": { "project_root": "/path" }
}
```

Response:

```json
{"id": 1, "result": [...]}
{"id": 1, "error": "recording not found"}
```

Event (engine → webview, forwarded as the `engine-event` Tauri event):

```json
{
  "event": {
    "type": "models.inference.progress",
    "data": { "stage": "embed", "fraction": 0.4, "detail": "…" },
    "job_id": "…"
  }
}
```

## Rules

- `id` correlates requests and responses; events carry no `id`.
- Long-running methods return quickly and stream `*.progress` events keyed by
  `job_id` — don't block waiting for the response.
- `params` keys are snake_case and match the handler signature in
  `packages/engine/src/universal_brain_engine/worker.py` (`METHODS` dict).
- Unknown methods return an error response; they never crash the worker.

## Frontend surface

`packages/desktop/src/services/backend.ts` wraps the Tauri commands:

- `engineCall<T>(method, params)` — generic JSON-RPC call
- `subscribeEngineEvents(handler)` — fan-out subscription, returns unsubscribe
- `readBinaryFile(path)` — engine-produced binaries (`.npy`) as `ArrayBuffer`

See [Engine methods](../api-reference/engine-methods.md) for the full method
table.
