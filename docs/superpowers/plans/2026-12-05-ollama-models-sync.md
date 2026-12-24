# Ollama Models Sync Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A stdlib-only Python script that mirrors the models installed on each configured Ollama server into the Ollama provider sections of `opencode.json`.

**Architecture:** One module `sync_ollama_models.py` of small pure functions (`tags_url`, `fetch_model_names`, `find_ollama_providers`, `sync_provider`) plus a `main(argv)` CLI wrapper. Tests live in `tests/test_sync_ollama_models.py` using stdlib `unittest`; unit tests patch `urllib.request.urlopen` / `fetch_model_names`, and one end-to-end test runs the real script against a local `http.server` serving `/api/tags`.

**Tech Stack:** Python 3.14 stdlib only (`urllib.request`, `json`, `argparse`, `http.server`, `unittest`, `pathlib`, `datetime`, `sys`).

**Spec:** `docs/superpowers/specs/2026-12-05-ollama-models-sync-design.md`

## Global Constraints

- No third-party dependencies; stdlib only.
- Tests use `unittest` (pytest is not installed). Run tests with: `python3 -m unittest discover -s tests -v` from the project root.
- The project directory is **not a git repo** → no commit steps; each task ends with a passing test run instead.
- Existing model entries are preserved value-for-value (incl. `context`/`output`); the script only adds/removes keys and adds new entries as `{"name": ...}`.
- Backup file naming: `opencode.json.bak.YYYYMMDD-HHMMSS` next to the config file.
- Default config path: `opencode.json` in the same directory as the script.

## Review Focus

- Server unreachable / HTTP error / malformed JSON for a provider → that provider untouched, error printed, exit non-zero only if **all** attempted providers failed. (Task 3)
- Config file is invalid JSON or missing → clear error on stderr, no backup written, exit 2. (Task 3)
- Provider has no `options.baseURL` → skipped with a warning, not a hard failure. (Task 3)
- Server reports zero models → that provider's `models` map is emptied (mirrors the server); removals are listed in the printed summary. (Task 2)
- Existing entries with `context`/`output` survive unchanged after sync. (Task 2)

---

### Task 1: URL building and fetching model names

**Files:**
- Create: `sync_ollama_models.py`
- Create: `tests/test_sync_ollama_models.py`

**Interfaces:**
- Produces:
  - `tags_url(base_url: str) -> str` — strips trailing `/` and a trailing `/v1`, appends `/api/tags`.
  - `fetch_model_names(base_url: str, timeout: float) -> list[str]` — GETs `tags_url(base_url)`, returns sorted model names from the `models[].name` fields; raises on HTTP/JSON errors (caller handles).

- [x] **Step 1: Write the failing tests**

In `tests/test_sync_ollama_models.py` (helper included):

```python
import json
import unittest
from unittest import mock

import sync_ollama_models as sync


class _FakeResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestTagsUrl(unittest.TestCase):
    def test_strips_v1(self):
        self.assertEqual(sync.tags_url("http://h:11434/v1"), "http://h:11434/api/tags")

    def test_strips_trailing_slash(self):
        self.assertEqual(sync.tags_url("http://h:11434/v1/"), "http://h:11434/api/tags")

    def test_no_v1_suffix(self):
        self.assertEqual(sync.tags_url("http://h:11434"), "http://h:11434/api/tags")


class TestFetchModelNames(unittest.TestCase):
    def test_returns_sorted_names(self):
        body = json.dumps({"models": [{"name": "b:1"}, {"name": "a:2"}]}).encode()
        with mock.patch.object(sync.urllib.request, "urlopen",
                               return_value=_FakeResponse(body)) as m:
            self.assertEqual(sync.fetch_model_names("http://h:11434/v1", 5.0),
                             ["a:2", "b:1"])
        self.assertTrue(m.call_count == 1)

    def test_skips_entries_without_name(self):
        body = json.dumps({"models": [{"name": "a:1"}, {"size": 1}, "junk"]}).encode()
        with mock.patch.object(sync.urllib.request, "urlopen",
                               return_value=_FakeResponse(body)):
            self.assertEqual(sync.fetch_model_names("http://h:11434/v1", 5.0), ["a:1"])

    def test_propagates_http_error(self):
        import urllib.error
        err = urllib.error.HTTPError("http://h", 500, "boom", None, None)
        with mock.patch.object(sync.urllib.request, "urlopen", side_effect=err):
            with self.assertRaises(urllib.error.HTTPError):
                sync.fetch_model_names("http://h:11434/v1", 5.0)
```

- [x] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest discover -s tests -v`
Expected: ERROR — `ModuleNotFoundError: No module named 'sync_ollama_models'`

- [x] **Step 3: Implement `tags_url` and `fetch_model_names` in `sync_ollama_models.py`**

- `tags_url`: `base = base_url.rstrip("/")`; if `base.endswith("/v1")`, strip it and `rstrip("/")` again; return `base + "/api/tags"`.
- `fetch_model_names`: `urllib.request.urlopen(urllib.request.Request(tags_url(base_url)), timeout=timeout)` inside a `with`; `json.loads(resp.read())`; names = `sorted(m["name"] for m in data.get("models", []) if isinstance(m, dict) and m.get("name"))`. Let HTTP/JSON errors propagate.
- Module imports at top: `import json, sys, urllib.request` (plus later tasks' imports added when needed).

- [x] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest discover -s tests -v`
Expected: all tests in `TestTagsUrl` and `TestFetchModelNames` PASS

---

### Task 2: Provider discovery and model-map sync

**Files:**
- Modify: `sync_ollama_models.py`
- Modify: `tests/test_sync_ollama_models.py`

**Interfaces:**
- Produces:
  - `find_ollama_providers(config: dict) -> list[str]` — keys of `config["provider"]` whose value is a dict with `"name" == "Ollama"`, in file order.
  - `sync_provider(config: dict, provider_key: str, server_names: list[str], keep_missing: bool) -> dict` — mutates `config["provider"][provider_key]["models"]` in place; returns summary `{"added": list[str], "removed": list[str], "kept": int}`.

- [x] **Step 1: Write the failing tests**

```python
class TestFindOllamaProviders(unittest.TestCase):
    def test_finds_name_ollama_only(self):
        config = {"provider": {"local-ollama": {"name": "Ollama"},
                               "local02-ollama": {"name": "Ollama"},
                               "llama.cpp": {"name": "llama-server (local)"}}}
        self.assertEqual(sync.find_ollama_providers(config),
                         ["local-ollama", "local02-ollama"])

    def test_skips_malformed_provider(self):
        config = {"provider": {"broken": "not-a-dict"}}
        self.assertEqual(sync.find_ollama_providers(config), [])


class TestSyncProvider(unittest.TestCase):
    def _config(self):
        return {"provider": {"local-ollama": {
            "models": {
                "qwen3.5:122b-ctx256k": {"name": "qwen3.5:122b-ctx256k",
                                         "context": 262144, "output": 65536},
                "stale:1": {"name": "stale:1"},
            }}}

    def test_adds_missing_and_preserves_existing(self):
        config = self._config()
        summary = sync.sync_provider(config, "local-ollama",
                                     ["qwen3.5:122b-ctx256k", "new:7"],
                                     keep_missing=False)
        models = config["provider"]["local-ollama"]["models"]
        self.assertEqual(summary["added"], ["new:7"])
        self.assertEqual(summary["removed"], ["stale:1"])
        self.assertEqual(summary["kept"], 1)
        self.assertEqual(models["qwen3.5:122b-ctx256k"],
                         {"name": "qwen3.5:122b-ctx256k",
                          "context": 262144, "output": 65536})
        self.assertEqual(models["new:7"], {"name": "new:7"})
        self.assertNotIn("stale:1", models)

    def test_keep_missing_retains_all(self):
        config = self._config()
        summary = sync.sync_provider(config, "local-ollama", ["stale:1"],
                                     keep_missing=True)
        self.assertEqual(summary["removed"], [])
        self.assertEqual(summary["kept"], 2)

    def test_empty_server_list_empties_map(self):
        config = self._config()
        summary = sync.sync_provider(config, "local-ollama", [],
                                     keep_missing=False)
        self.assertEqual(sorted(summary["removed"]),
                         ["qwen3.5:122b-ctx256k", "stale:1"])
        self.assertEqual(config["provider"]["local-ollama"]["models"], {})

    def test_creates_models_key_when_absent(self):
        config = {"provider": {"local-ollama": {}}}
        sync.sync_provider(config, "local-ollama", ["a:1"], keep_missing=False)
        self.assertEqual(config["provider"]["local-ollama"]["models"],
                         {"a:1": {"name": "a:1"}})
```

- [x] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest discover -s tests -v`
Expected: FAIL/ERROR — `AttributeError: module 'sync_ollama_models' has no attribute 'find_ollama_providers'`

- [x] **Step 3: Implement both functions**

- `find_ollama_providers`: `[k for k, v in config.get("provider", {}).items() if isinstance(v, dict) and v.get("name") == "Ollama"]`.
- `sync_provider`: `models = config["provider"][provider_key].setdefault("models", {})`; `server_set = set(server_names)`; `removed = sorted(k for k in models if k not in server_set)`; if not `keep_missing`, delete those keys; `added = [n for n in server_names if n not in models]` (computed **after** deletions, before insertion); insert `models[n] = {"name": n}` for each added name; `kept = sum(1 for k in models if k in server_set)`; return the summary dict.

- [x] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest discover -s tests -v`
Expected: all PASS

---

### Task 3: CLI (`main`) — config I/O, backup, dry-run, error handling

**Files:**
- Modify: `sync_ollama_models.py`
- Modify: `tests/test_sync_ollama_models.py`

**Interfaces:**
- Consumes: `tags_url`, `fetch_model_names`, `find_ollama_providers`, `sync_provider` (Task 1–2).
- Produces: `main(argv: list[str] | None = None) -> int` — argparse flags `--config PATH`, `--keep-missing`, `--dry-run`, `--timeout FLOAT` (default `10.0`); returns process exit code. Exit codes: `0` success (or nothing to do), `1` all attempted providers failed, `2` config unreadable/invalid.

- [x] **Step 1: Write the failing tests**

```python
import io
import contextlib
import tempfile
import sys
from pathlib import Path


class TestMain(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config_path = Path(self.tmp.name) / "opencode.json"
        self.addCleanup(self.tmp.cleanup)

    def _write_config(self, config):
        self.config_path.write_text(json.dumps(config), encoding="utf-8")

    def _run_main(self, argv, fetch=None):
        with mock.patch.object(sync, "fetch_model_names",
                               fetch or (lambda url, timeout: ["m:1"])):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                code = sync.main(argv)
        return code, buf.getvalue()

    def _base_config(self):
        return {"provider": {"local-ollama": {"name": "Ollama",
                                              "options": {"baseURL": "http://h:11434/v1"},
                                              "models": {"old:1": {"name": "old:1"}}}}}

    def test_dry_run_writes_nothing(self):
        self._write_config(self._base_config())
        before = self.config_path.read_text()
        code, out = self._run_main(["--config", str(self.config_path), "--dry-run"])
        self.assertEqual(code, 0)
        self.assertEqual(self.config_path.read_text(), before)
        self.assertIn("m:1", out)

    def test_updates_config_and_creates_backup(self):
        self._write_config(self._base_config())
        code, out = self._run_main(["--config", str(self.config_path)])
        self.assertEqual(code, 0)
        models = json.loads(self.config_path.read_text())["provider"]["local-ollama"]["models"]
        self.assertIn("m:1", models)
        self.assertNotIn("old:1", models)
        backups = list(self.config_path.parent.glob("opencode.json.bak.*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(json.loads(backups[0].read_text()), self._base_config())

    def test_invalid_config_exits_2_without_backup(self):
        self.config_path.write_text("{not json", encoding="utf-8")
        code, out = self._run_main(["--config", str(self.config_path)])
        self.assertEqual(code, 2)
        self.assertEqual(list(self.config_path.parent.glob("opencode.json.bak.*")), [])

    def test_all_providers_failed_exits_1(self):
        self._write_config(self._base_config())
        def boom(url, timeout):
            raise OSError("unreachable")
        code, out = self._run_main(["--config", str(self.config_path)], fetch=boom)
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(self.config_path.read_text()), self._base_config())

    def test_partial_failure_exits_0(self):
        config = {"provider": {
            "ok-ollama": {"name": "Ollama", "options": {"baseURL": "http://ok:11434/v1"}},
            "bad-ollama": {"name": "Ollama", "options": {"baseURL": "http://bad:11434/v1"}},
        }}
        self._write_config(config)
        def fetch(url, timeout):
            if "bad" in url:
                raise OSError("unreachable")
            return ["m:1"]
        code, out = self._run_main(["--config", str(self.config_path)], fetch=fetch)
        self.assertEqual(code, 0)
        models = json.loads(self.config_path.read_text())["provider"]["ok-ollama"]["models"]
        self.assertIn("m:1", models)

    def test_missing_baseurl_skipped_with_warning(self):
        config = {"provider": {"no-url": {"name": "Ollama"}}}
        self._write_config(config)
        code, out = self._run_main(["--config", str(self.config_path)])
        self.assertEqual(code, 0)
        self.assertIn("no-url", out)
```

- [x] **Step 2: Run tests to verify they fail**

Run: `python3 -m unittest discover -s tests -v`
Expected: FAIL/ERROR — `AttributeError: module 'sync_ollama_models' has no attribute 'main'`

- [x] **Step 3: Implement `main` and the `if __name__ == "__main__": sys.exit(main())` guard**

Behavior, in order:
1. `argparse.ArgumentParser` with the four flags; `--timeout` is `type=float, default=10.0`; config default = `Path(__file__).resolve().parent / "opencode.json"`.
2. Read + `json.loads` the config; on `OSError`/`json.JSONDecodeError` print `error: cannot read config ...` to stderr and return `2`.
3. `providers = find_ollama_providers(config)`; if empty, print a warning and return `0`.
4. For each provider key: get `baseURL = config["provider"][key].get("options", {}).get("baseURL")`; if falsy → print warning, continue (not a failure). Else try `names = fetch_model_names(baseURL, args.timeout)`, `summary = sync_provider(...)`; print per-provider summary lines (provider, added, removed, kept); on any `Exception` print `error: <key> (<baseURL>): <exception>` and mark it failed.
5. If not `args.dry_run` and at least one provider was attempted successfully: write backup `opencode.json.bak.` + `datetime.now().strftime("%Y%m%d-%H%M%S")` via `shutil.copy2`, then write the updated config with `json.dump(config, f, indent=2)` + trailing newline (UTF-8).
6. Return `1` if every attempted provider failed, else `0`.

- [x] **Step 4: Run tests to verify they pass**

Run: `python3 -m unittest discover -s tests -v`
Expected: all PASS

---

### Task 4: End-to-end verification against a real local HTTP server

**Files:**
- Modify: `tests/test_sync_ollama_models.py` (add one integration test)

**Interfaces:**
- Consumes: the full module via subprocess (no patching).

- [x] **Step 1: Write the failing/integration test**

```python
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class TestEndToEnd(unittest.TestCase):
    def test_sync_against_local_server(self):
        payload = json.dumps({"models": [{"name": "e2e-model:latest"},
                                         {"name": "e2e-other:7b"}]}).encode()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/api/tags":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        port = server.server_address[1]

        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "opencode.json"
            config_path.write_text(json.dumps({"provider": {"srv": {
                "name": "Ollama",
                "options": {"baseURL": f"http://127.0.0.1:{port}/v1"}}}}),
                encoding="utf-8")
            script = Path(sync.__file__).resolve()
            result = subprocess.run(
                [sys.executable, str(script), "--config", str(config_path)],
                capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            models = json.loads(config_path.read_text())["provider"]["srv"]["models"]
            self.assertEqual(sorted(models), ["e2e-model:latest", "e2e-other:7b"])
```

- [x] **Step 2: Run the full suite**

Run: `python3 -m unittest discover -s tests -v`
Expected: all PASS, including the end-to-end test (this exercises real `urllib`, file I/O, and backup creation).

- [x] **Step 3: Smoke-run against the real config (read-only)**

Run: `python3 sync_ollama_models.py --dry-run`
Expected: either a summary of what would change (if `10.91.92.114` / `10.91.93.100` are reachable from this machine), or per-provider connection errors and exit code 1 — either outcome confirms the CLI works; nothing is written. Report which happened.
