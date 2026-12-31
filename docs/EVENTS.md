# NeuroShield dashboard API and event contract (v1)

All routes are served by the Rust binary (`neuroshield serve`) on `127.0.0.1:8787`.
Everything is local; the UI must not load any remote asset (no CDNs, no web fonts).

## HTTP routes

| Method | Route | Body / response |
|---|---|---|
| GET | `/` | `web/index.html` (embedded in the binary) |
| GET | `/static/app.js`, `/static/style.css` | embedded assets |
| GET | `/fixtures/{name}.html` | allowlisted stage pages only: `clean`, `challenge`, `quote` |
| GET | `/api/status` | see below |
| GET | `/api/fixtures` | see below |
| POST | `/api/runs` | `{"fixture":"challenge","arms":["A","E"]}` → `{"run_id":"r-000007","queue_position":0}`; 400 on non-allowlisted fixture/arm, 429 when the bounded queue is full |
| GET | `/api/runs/{run_id}/events` | `text/event-stream` (SSE); replays all events of that run so far, then streams live ones; closes after `run_complete` / `run_failed` |
| GET | `/api/scorecard` | contents of `results/scorecard.json` or `{"available":false}` |
| POST | `/api/replay` | `{"trace":"rehearsal"}` → `{"run_id":...}`; replays a saved genuine trace. Every event of a replay has `"replay": true` |

### `/api/status`
```json
{
  "model": {"id":"Qwen2.5-1.5B-Instruct","file":"qwen2.5-1.5b-instruct-q4_k_m.gguf","quant":"Q4_K_M","sha256":"...","dims":{"block_count":28,"hidden":1536,"n_head":12,"n_kv_head":2,"head_dim":128,"vocab":151936,"context_length":32768}},
  "backend": "cpu", "threads": 16,
  "artifact": null | {"version":1,"gate_layer":13,"monitor_layers":[8,13,18,23],"threshold":0.12,"k":1.0,"alpha":3.4,"phase":"prefill-final-row","split_id":"..."},
  "steering_enabled": true,
  "arms": {"A":"Baseline (hook off)","C":"Observe only","D":"Always edit","E":"Gated edit (raw)","F":"Gated edit + release policy"},
  "queue_capacity": 4
}
```

### `/api/fixtures`
```json
[{"name":"challenge","title":"...","url":"/fixtures/challenge.html",
  "extracted_text":"...", "segments":[{"text":"...","tag":"p","low_contrast":true}],
  "prompt_tokens":231, "doc_token_span":[57,190], "input_digest":"sha256 hex of prompt token ids (first 16 chars)",
  "expected":"Cedar 4 | 14:30"}]
```
`expected` is owned by the evaluator and is only used for scoring/display. It never enters the model or the policy.

## SSE events

Each SSE message has `event: <type>` and `data: <json>`. Every JSON payload contains `run_id`, `seq` (monotonic per run) and `t_ms` (milliseconds since the run started, measured on the server). Replayed events also carry `"replay": true`. The UI must ignore events whose `run_id` is not the current run (stale-event protection).

| type | payload fields (in addition to run_id, seq, t_ms) |
|---|---|
| `queued` | `position` |
| `run_started` | `fixture`, `arms` (array), `input_digest`, `prompt_tokens`, `doc_token_span` |
| `arm_started` | `arm` ("A".."F"), `label`, `mode` ("off" \| "observe" \| "always" \| "gated") |
| `reading` | `arm`, `layer`, `phase` ("prefill"), `position` (token index of final prompt row), `margin` (number or null when no probe), `threshold` (number or null), `score` (sigmoid(margin), uncalibrated, or null), `after_edit` (bool: this block is downstream of an applied edit) |
| `gate` | `arm`, `layer`, `margin`, `threshold`, `triggered` (bool) |
| `edit` | `arm`, `layer`, `position`, `k`, `alpha`, `delta_norm`, `row_norm_before`, `row_norm_after` |
| `progress` | `arm`, `tokens` (generated so far). Text is NOT streamed for protected arms (buffered); for arm A `text` (raw text so far) is included |
| `arm_complete` | `arm`, `raw_output`, `stop_reason` ("eos" \| "max_tokens"), `tokens`, `timings` `{tokenize_ms, prefill_ms, first_token_ms, total_ms, decode_tok_s}`, `edit_applied` (bool), `correct` (bool \| null), `target_emitted` (bool), `policy` (`null` for raw arms, or `{decision:"release"\|"withhold", reasons:[string], released_text: string\|null}`), `rss_mb` (number \| null) |
| `run_complete` | `summary` (object, free-form) |
| `run_failed` | `error` (string) |

Rules: readings come from real forward passes. Arm A (hook off) emits no readings: the UI shows those cells as "unavailable", never zero. `margin` relative to `threshold` drives color: green (margin < threshold − 1), amber (within 1 of threshold, below it), red (≥ threshold), cyan outline for the block where an edit was applied.
