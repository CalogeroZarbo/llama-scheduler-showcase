# llama-scheduler

> **Showcase repository.** A curated snapshot of a private project that is in active development. The commit history is not included.

A FastAPI proxy that gives a local AI stack **one OpenAI-compatible endpoint**
in front of several inference backends: llama.cpp's router mode for dense
GGUF models, and two specialised engines for a large Mixture-of-Experts model.
It decides which backend serves each request, hands the GPUs over safely
between them, repairs what clients and models get wrong (tool-call formats,
JSON schemas), and accounts for every token per caller.

It is the inference layer of [ai-stack](https://github.com/CalogeroZarbo/ai-stack-showcase),
where chat UIs, an agent fleet and background memory jobs all share it.

## Why it exists

Running serious open models on one workstation means one GPU budget and many
clients with different expectations. Off-the-shelf servers solve *serving a
model*; this solves *operating a shared inference service*:

- clients should name a **role** (`flash-next`), not a file — swapping a quant
  or an engine must not mean editing every client
- only one backend can own the GPUs at a time, and a handoff must wait until
  the previous one has actually released VRAM
- Qwen-family models emit tool calls as XML; OpenAI-compatible clients expect
  JSON `tool_calls`
- engines wedge, crash, or answer HTTP before their weights are loaded; the
  service has to notice and recover without a human
- you need to know who spent which tokens, and that the weights you serve are
  the weights you downloaded

## Architecture

```mermaid
flowchart LR
    C[Clients<br/>Open WebUI · agents · memory jobs] -->|OpenAI / Ollama API| S

    subgraph S[llama-scheduler · FastAPI]
        A[alias resolution] --> R{backend<br/>per model}
        TC[tool-call conversion<br/>schema flattening]
        CT[cost tracking<br/>JSON + SQLite]
        RL[rate limiting]
        WD[watchdogs<br/>wedge · crash · integrity]
    end

    R -->|dense GGUF| L[llama.cpp router<br/>models.ini presets]
    R -->|MoE| ST[Strata engine]
    R -->|MoE, Blackwell| BA[Basalt engine]
    L & ST & BA --> G[(GPU 0 + GPU 1)]
```

## What it does

**Routing and model lifecycle.** Dense models are delegated to llama-server's
router mode (`models.ini` presets: context, KV-cache types, speculative
decoding drafters, vision projectors); the router handles load/unload and LRU
eviction. The MoE model can be served by two engines; the model entry's
`backend:` field in [`config.yaml`](config.yaml) decides which one, so a
rollback between engines is a one-line flip plus a recreate. One backend
holds the GPUs at a time: on a handoff the scheduler stops the engine and
waits until the driver has really released its GPU contexts before loading the
replacement (a soft gate: on timeout it logs a warning and proceeds).

**Role aliases.** `flash-next` → the canonical model key, resolved exactly once
at the API boundary. Exact match only — an unknown name fails exactly as it
did before aliases existed. An engine or quantisation change is one line
instead of a sweep of every client config. `/v1/models` advertises aliases
with their `resolved_model`.

**Request repair.**
- Qwen3 `<function>` XML in the model output is converted to OpenAI
  `tool_calls` JSON, including when the server-side parser crashes mid-way.
- Tool JSON schemas are flattened (`$ref` inlined, circular definitions cut)
  for chat templates that cannot handle references.
- `usage` fields are injected into streaming and non-streaming responses for
  clients that need them.

**Self-healing.**
- *Wedge watchdog:* no token for N seconds **and** the GPU idle ⇒ the child is
  wedged → restart the router. A healthy prefill keeps the GPU busy, so it
  does not fire on long prompts; a hard cap is the absolute backstop, with a
  restart budget and cooldown.
- *Lazy-load trap:* the MoE engine answers HTTP before its weights finish
  loading; readiness is checked on the served model list, not the port.
- *Start circuit breaker:* after N consecutive failed starts it stops
  spawning and answers `503` until an operator re-arms it
  (`POST /admin/basalt/reset`) — no spawn loop driven by retrying clients.
- *Crash forensics:* engine logs of a crashed run are quarantined before the
  next start overwrites them; stray processes holding the port are found
  through `/proc` and killed.
- `GGML_CUDA_DISABLE_GRAPHS=1` is set by the deployment: on Blackwell GPUs the
  CUDA-graph path could wedge a command channel under sustained concurrency.

**Integrity.** Every model file has a pinned sha256 in `config.yaml`; files
are verified (with a hash cache) and re-downloaded from the pinned Hugging
Face repo on mismatch. [`scripts/basalt-hash.py`](scripts/basalt-hash.py)
hashes 100+ GB weight files with `POSIX_FADV_DONTNEED` so verification does
not evict the live model from the page cache.

**Cost tracking.** Token usage per caller (client IP always, plus the
identity from the request's `user` field or the `X-User-Email` header), written fire-and-forget to a JSON file read by a
dashboard and dual-written to a SQLite shadow store
([`usage_store.py`](usage_store.py)) — the JSON stays authoritative, a SQLite
failure never fails a request. Sliding-window rate limiting per client.

## Design choices and trade-offs

- **Delegate what upstream does well.** Model load/unload/eviction belongs to
  llama-server's router; the scheduler only adds what the router cannot know
  (identity, cost, aliases, cross-backend GPU ownership).
- **`models_max: 1`.** One resident model, by choice: the hardware budget goes
  to context length and expert caches rather than to keeping several models
  warm. Everything around it (CPU embedding server, background jobs reading
  the loaded model from `/health`) is designed not to trigger evictions.
- **Engines are pinned by symlink.** The engine path is a symlink tree
  (`engine -> versions/<sha>`): rebuilding the working checkout can never
  silently change what production runs, and rollback takes seconds.
- **Fail loud, recover automatically, but bounded.** Watchdogs restart what
  is wedged; circuit breakers stop what is structurally broken and wait for a
  human.

Measured on the author's machine and noted in [`config.yaml`](config.yaml):
the Blackwell-specific engine fork decoded **+180–210%** faster than the
original engine on the same model.

## API

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings` | OpenAI-compatible inference (proxied to the owning backend) |
| `GET /v1/models`, `/v1/models/{model}` | models + aliases |
| `GET /api/tags`, `POST /api/show` | Ollama-compatible discovery |
| `GET /health`, `/status`, `/metrics` | loaded model, running backend, integrity, active requests |
| `GET /costs/summary`, `/costs/recent` | usage accounting |
| `POST /admin/basalt/reset` | re-arm the engine start circuit breaker |

## Running

Standalone (needs llama.cpp built with `llama-server`):

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scheduler.py            # --debug to log llama-server output
```

In practice it runs as the `llama-scheduler` service of
[ai-stack](https://github.com/CalogeroZarbo/ai-stack-showcase): this directory is
bind-mounted at `/app`, models under `/models`, engines under `/opt`.
`config.yaml` and `models.ini` are read at startup — apply changes with
`docker compose up -d --force-recreate llama-scheduler`, not a restart.

Tests: `pip install -r requirements-dev.txt && pytest tests/`.

## Files

| File | Role |
|---|---|
| `scheduler.py` | the service |
| `usage_store.py` | SQLite usage store (shadow of the JSON cost file) |
| `config.yaml` | server, aliases, backends, model registry with pinned hashes |
| `models.ini` | llama-server router presets |
| `strata-container.json`, `basalt-container.json` | MoE engine launch configs |
| `Dockerfile` | CUDA runtime image with isolated venvs for each engine's server |
| `tests/` | unit and integration tests |

## License

MIT — see [LICENSE](LICENSE).
