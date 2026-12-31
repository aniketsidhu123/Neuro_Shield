# NeuroShield Dashboard Mock Server (Throwaway)

This folder contains a **throwaway** local Node.js mock server (`mock_server.mjs`) used solely to self-test the static frontend routes, JS parsing, SSE lifecycle, and UI rendering before or independently of the Rust backend.

- Always reports `backend: "MOCK"` in `GET /api/status`.
- Uses placeholder/synthetic values — **never** use for benchmarking, evaluation, or live stage demos.
- Zero external dependencies (Node.js standard library only).

## Usage

```powershell
node f:\Firewall_Security\web\mock\mock_server.mjs
```

Environment variables:
- `PORT` (default `8788`; use `0` for an ephemeral port)
- `MOCK_STEP_MS` (default `40`; delay between SSE events in ms)
- `MOCK_SCORECARD=1` (returns a clearly labeled mock scorecard instead of `{"available":false}`)
- `MOCK_QUEUE_FULL=1` (returns HTTP `429` on `POST /api/runs`)
