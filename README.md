# sync_ollama_models.py

Keeps the Ollama provider sections of [`opencode.json`](opencode.json) in sync with the
models actually installed on each Ollama server.

For every provider in `opencode.json` whose `name` is `"Ollama"`, the script asks the
server for its model list (`GET <server>/api/tags`), then mirrors that list into the
provider's `models` map: models the server has that the config doesn't are added,
models the server no longer lists are removed, and entries you already had are left
exactly as they were — including any hand-set `context`/`output` values.

## Requirements

- Python **3.10+** — standard library only, no third-party packages
  (see [`requirements.txt`](requirements.txt)).
- Network access to each Ollama server referenced by a provider's base URL
  (`options.baseURL` in V1 configs, `settings.baseURL` in V2 configs).

## Usage

Run it from this directory:

```bash
python3 sync_ollama_models.py
```

That reads [`opencode.json`](opencode.json) (next to the script by default), contacts
every Ollama provider, prints a per-provider summary of what changed, writes a
timestamped backup of the config, and saves the updated config.

### Options

| Flag | Default | Meaning |
|------|---------|---------|
| `--config PATH` | `opencode.json` next to the script | Which config file to update |
| `--dry-run` | off | Print what would change; write nothing |
| `--keep-missing` | off | Keep configured models the server no longer lists (instead of removing them) |
| `--timeout SECS` | `10` | Per-request timeout for server calls |
| `-h`, `--help` | — | Show help |

### Examples

Preview changes without touching anything:

```bash
python3 sync_ollama_models.py --dry-run
```

Add new server models but never delete configured ones (e.g. you keep local
overrides the servers don't serve):

```bash
python3 sync_ollama_models.py --keep-missing
```

Sync a different config file, with a longer timeout for a slow server:

```bash
python3 sync_ollama_models.py --config /path/to/opencode.json --timeout 30
```

## How it works

For each provider key in `config["provider"]` (V1 layout) or
`config["providers"]` (V2 layout) whose value has `"name": "Ollama"`:

1. **Derive the server URL.** The provider's base URL — `options.baseURL` in
   V1 layouts, `settings.baseURL` in V2 layouts (e.g.
   `http://10.91.92.114:11434/v1`) — is stripped of a trailing `/v1` to get
   the Ollama server root.
2. **Fetch the server's model list** via `GET <root>/api/tags` and sort the names.
3. **Look up context for newly added models only.** For each model the server
   reports that is *not already in the config*, the script calls
   `POST <root>/api/show` and extracts a context length (see below). Models
   already present in the config are never re-queried or modified.
4. **Mirror the list into the config's `models` map:**
   - *Added*: every server model missing from the config is written in the
     shape of its section — V1: `{"name": ..., "context": ...}`,
     V2: `{"modelID": ..., "name": ..., "limit": {"context": ...}}`
     (`context`/`limit` only when the server reported one).
   - *Removed*: every configured model the server no longer lists is deleted
     (unless `--keep-missing`). Removal matches names **exactly** — tag case
     included, so a config entry `laguna-s-2.1:q4_k_m-ctx256k` is removed when
     the server serves `laguna-s-2.1:q4_K_M-ctx256k`.
   - *Kept*: all pre-existing entries are preserved value-for-value — the script
     never edits or deletes a `context`/`output` value you set yourself.
5. **Write.** Unless `--dry-run` and at least one provider succeeded, the script
   copies the current config to `<config>.bak.<YYYYMMDD-HHMMSS>` and writes the
   updated JSON back (2-space indent, trailing newline). Non-Ollama providers
   (e.g. `llama.cpp`) are not touched.

### Context resolution

Ollama builds differ in how they report context, so `show_context()` tries three
sources in order and uses the first one that yields a positive number:

1. `serving_context_length` — the context the server is actually serving
   (present on newer API builds).
2. The Modelfile's `num_ctx` parameter (the `parameters` text field of
   `/api/show`, i.e. what `ollama show --modelfile` prints). Values are parsed
   as floats because Ollama renders large ones in scientific notation
   (e.g. `1.048576e+06` for 1M) and are normalized back to integers.
3. The model file's maximum — the largest `model_info.<arch>.context_length`
   (the legacy `modelinfo` spelling is accepted too).

If the server reports none of these (e.g. for some embedding or image models),
the added entry simply has no `context` key.

### Exit codes

| Code | Meaning |
|------|---------|
| `0` | Success (including "no Ollama providers found — nothing to do") |
| `1` | Every attempted provider failed |
| `2` | Config file missing or not valid JSON |

A provider that fails (server down, timeout, etc.) is reported on stderr and
skipped; the config is still written if at least one provider succeeded, so one
dead server can't block syncing the others.

## Tests

The test suite (stdlib `unittest`, no pytest needed) covers URL derivation, model
fetching, context resolution (including the scientific-notation quirk), the
sync semantics (add/remove/keep, `--keep-missing`), and CLI behaviour:

```bash
python3 -m unittest discover -s tests
```

## Project layout

```
sync_ollama_models.py   the script (stdlib only)
opencode.json           the live config it updates
opencode.json.bak.*     timestamped backups created on each write
tests/                  unittest suite
requirements.txt         documents that there are no third-party deps
docs/superpowers/       design doc and implementation plan
.superpowers/            work ledger for this task
```
