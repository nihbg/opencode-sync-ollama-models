# Design: Ollama model sync script (small change)

## Intent
A single-file Python script (`sync_ollama_models.py`) that keeps the Ollama
provider sections of `opencode.json` in sync with the models actually
installed on the configured Ollama servers.

## Goals
- For every provider in `opencode.json` whose `name` is `"Ollama"`, query
  its server: strip the trailing `/v1` from `options.baseURL` and call
  `GET <base>/api/tags` (the Ollama API's model list endpoint).
- Update that provider's `models` map:
  - Models the server reports that are **not** in the config get added as
    `{"name": "<model>"}`.
  - Existing entries are **preserved as-is** (keeps `context`/`output`
    settings on entries like `qwen3.8-flash-next:...`).
  - Config entries no longer present on the server are **removed** by
    default; `--keep-missing` disables that removal.
- Write a timestamped backup (`opencode.json.bak.YYYYMMDD-HHMMSS`) before
  overwriting, then write the updated JSON (2-space indent; note: the
  original file's mixed tab/space indentation is normalized).

## Non-goals
- No context/output inference (Ollama's API doesn't report them).
- No changes to non-Ollama providers (`llama.cpp` section untouched).
- No third-party dependencies — stdlib only (`urllib`, `json`, `argparse`).

## Approaches considered
1. **Stdlib urllib against `/api/tags` per provider (chosen)** — zero
   dependencies, works anywhere Python 3 runs.
2. `requests`-based — same logic, adds a dependency for no gain.
3. Shell out to `ollama list` — requires the Ollama CLI on PATH and doesn't
   map cleanly to remote servers' base URLs.

## CLI
```
python3 sync_ollama_models.py [--config PATH] [--keep-missing] [--dry-run] [--timeout SECONDS]
```
- `--dry-run`: print what would change, write nothing.
- Default config path: `opencode.json` next to the script.

## Failure behavior
- If a server is unreachable or returns bad JSON, that provider is left
  untouched, the error is printed, and the script exits non-zero only if
  *all* providers failed.
