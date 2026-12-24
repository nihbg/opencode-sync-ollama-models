import contextlib
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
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


class TestShowContext(unittest.TestCase):
    def _show(self, body):
        with mock.patch.object(sync.urllib.request, "urlopen",
                               return_value=_FakeResponse(json.dumps(body).encode())):
            return sync.show_context("http://h:11434/v1", "m:1", 5.0)

    def test_prefers_serving_context_length(self):
        body = {"serving_context_length": 262144,
                "model_info": {"qwen.context_length": 1048576}}
        self.assertEqual(self._show(body), 262144)

    def test_falls_back_to_model_info_max(self):
        body = {"serving_context_length": None,
                "model_info": {"a.context_length": 4096, "b.context_length": 32768}}
        self.assertEqual(self._show(body), 32768)

    def test_supports_legacy_modelinfo_key(self):
        body = {"modelinfo": {"a.context_length": 8192}}
        self.assertEqual(self._show(body), 8192)

    def test_parses_scientific_notation_num_ctx(self):
        # Ollama renders some large num_ctx values as floats in sci notation
        # (observed: "num_ctx 1.048576e+06" for 1M-context models)
        body = {"parameters": "num_ctx                        1.048576e+06\n"
                              "temperature                    1"}
        self.assertEqual(self._show(body), 1048576)

    def test_returns_none_when_no_context_info(self):
        self.assertIsNone(self._show({"serving_context_length": None,
                                      "model_info": {}}))

    def test_parses_num_ctx_from_parameters_when_serving_absent(self):
        body = {"parameters": "num_ctx                        524288\n"
                              "temperature                    1",
                "model_info": {"nemotron.context_length": 1048576}}
        self.assertEqual(self._show(body), 524288)

    def test_serving_context_length_takes_precedence_over_parameters(self):
        body = {"serving_context_length": 262144,
                "parameters": "num_ctx 524288"}
        self.assertEqual(self._show(body), 262144)

    def test_falls_through_parameters_to_model_info_without_num_ctx(self):
        body = {"parameters": "temperature 1",
                "model_info": {"bert.context_length": 8192}}
        self.assertEqual(self._show(body), 8192)


class TestFindOllamaProviders(unittest.TestCase):
    def test_finds_name_ollama_only(self):
        config = {"provider": {"local-ollama": {"name": "Ollama"},
                               "local02-ollama": {"name": "Ollama"},
                               "llama.cpp": {"name": "llama-server (local)"}}}
        self.assertEqual(sync.find_ollama_providers(config),
                         [("provider", "local-ollama"),
                          ("provider", "local02-ollama")])

    def test_skips_malformed_provider(self):
        config = {"provider": {"broken": "not-a-dict"}}
        self.assertEqual(sync.find_ollama_providers(config), [])

    def test_finds_providers_under_v2_providers_key(self):
        config = {"providers": {"local-ollama": {"name": "Ollama"},
                                "other": {"name": "something else"}}}
        self.assertEqual(sync.find_ollama_providers(config),
                         [("providers", "local-ollama")])

    def test_finds_providers_in_both_sections(self):
        config = {"provider": {"a-ollama": {"name": "Ollama"}},
                  "providers": {"b-ollama": {"name": "Ollama"}}}
        self.assertEqual(sync.find_ollama_providers(config),
                         [("provider", "a-ollama"), ("providers", "b-ollama")])


class TestSyncProvider(unittest.TestCase):
    def _config(self):
        return {"provider": {"local-ollama": {
            "models": {
                "qwen3.5:122b-ctx256k": {"name": "qwen3.5:122b-ctx256k",
                                         "context": 262144, "output": 65536},
                "stale:1": {"name": "stale:1"},
            }}}}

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

    def test_contexts_fill_added_entries_only(self):
        config = self._config()
        summary = sync.sync_provider(config, "local-ollama",
                                     ["qwen3.5:122b-ctx256k", "new:7"],
                                     keep_missing=False,
                                     contexts={"new:7": 8192})
        models = config["provider"]["local-ollama"]["models"]
        self.assertEqual(models["new:7"], {"name": "new:7", "context": 8192})
        self.assertEqual(models["qwen3.5:122b-ctx256k"],
                         {"name": "qwen3.5:122b-ctx256k",
                          "context": 262144, "output": 65536})
        self.assertEqual(summary["added"], ["new:7"])

    def test_v2_section_writes_v2_entry_shape(self):
        config = {"providers": {"local-ollama": {"models": {
            "keep:1": {"modelID": "keep:1", "name": "keep:1",
                       "limit": {"context": 262144, "output": 65536}},
            "stale:1": {"modelID": "stale:1", "name": "stale:1"},
        }}}}
        summary = sync.sync_provider(config, "local-ollama",
                                     ["keep:1", "new:7"],
                                     keep_missing=False,
                                     contexts={"new:7": 8192},
                                     section="providers")
        models = config["providers"]["local-ollama"]["models"]
        self.assertEqual(summary["added"], ["new:7"])
        self.assertEqual(summary["removed"], ["stale:1"])
        self.assertEqual(summary["kept"], 1)
        self.assertEqual(models["new:7"],
                         {"modelID": "new:7", "name": "new:7",
                          "limit": {"context": 8192}})
        self.assertEqual(models["keep:1"],
                         {"modelID": "keep:1", "name": "keep:1",
                          "limit": {"context": 262144, "output": 65536}})
        self.assertNotIn("stale:1", models)

    def test_v2_section_without_contexts_omits_limit(self):
        config = {"providers": {"srv": {}}}
        sync.sync_provider(config, "srv", ["a:1"], keep_missing=False,
                           section="providers")
        self.assertEqual(config["providers"]["srv"]["models"],
                         {"a:1": {"modelID": "a:1", "name": "a:1"}})


class TestMain(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config_path = Path(self.tmp.name) / "opencode.json"
        self.addCleanup(self.tmp.cleanup)

    def _write_config(self, config):
        self.config_path.write_text(json.dumps(config), encoding="utf-8")

    def _run_main(self, argv, fetch=None, context=None):
        with mock.patch.object(sync, "fetch_model_names",
                               fetch or (lambda url, timeout: ["m:1"])), \
             mock.patch.object(sync, "show_context",
                               context or (lambda url, name, timeout: None)):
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

    def test_main_fills_context_for_added_models(self):
        self._write_config(self._base_config())
        calls = []

        def context(url, name, timeout):
            calls.append(name)
            return 8192

        code, out = self._run_main(["--config", str(self.config_path)],
                                   context=context)
        self.assertEqual(code, 0)
        models = json.loads(self.config_path.read_text())["provider"]["local-ollama"]["models"]
        self.assertEqual(models["m:1"], {"name": "m:1", "context": 8192})
        self.assertEqual(calls, ["m:1"])

    def test_main_skips_context_lookup_for_existing_models(self):
        self._write_config(self._base_config())
        calls = []

        def context(url, name, timeout):
            calls.append(name)
            return 4096

        def fetch(url, timeout):
            return ["old:1", "new:1"]

        code, out = self._run_main(["--config", str(self.config_path)],
                                    fetch=fetch, context=context)
        self.assertEqual(code, 0)
        self.assertEqual(calls, ["new:1"])
        models = json.loads(self.config_path.read_text())["provider"]["local-ollama"]["models"]
        self.assertEqual(models["old:1"], {"name": "old:1"})
        self.assertEqual(models["new:1"], {"name": "new:1", "context": 4096})

    def test_v2_providers_section_syncs_with_limit_entries(self):
        config = {"providers": {"local-ollama": {
            "name": "Ollama",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {"baseURL": "http://h:11434/v1"},
            "models": {"old:1": {"modelID": "old:1", "name": "old:1"}}}}}
        self._write_config(config)
        code, out = self._run_main(["--config", str(self.config_path)],
                                    context=lambda url, name, timeout: 8192)
        self.assertEqual(code, 0)
        models = json.loads(self.config_path.read_text())["providers"]["local-ollama"]["models"]
        self.assertEqual(models["m:1"], {"modelID": "m:1", "name": "m:1",
                                         "limit": {"context": 8192}})
        self.assertNotIn("old:1", models)

    def test_v2_settings_baseurl_is_used_for_requests(self):
        config = {"providers": {"local-ollama": {
            "name": "Ollama",
            "settings": {"baseURL": "http://h:11434/v1"}}}}
        self._write_config(config)
        urls = []

        def fetch(url, timeout):
            urls.append(url)
            return ["m:1"]

        code, out = self._run_main(["--config", str(self.config_path)], fetch=fetch)
        self.assertEqual(code, 0)
        self.assertEqual(urls, ["http://h:11434/v1"])


class TestEndToEnd(unittest.TestCase):
    def _serve_tags(self, payload):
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
        return server.server_address[1]

    def _run_script(self, config):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "opencode.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            script = Path(sync.__file__).resolve()
            result = subprocess.run(
                [sys.executable, str(script), "--config", str(config_path)],
                capture_output=True, text=True, timeout=30)
            return result, config_path.read_text()

    def test_sync_against_local_server(self):
        payload = json.dumps({"models": [{"name": "e2e-model:latest"},
                                         {"name": "e2e-other:7b"}]}).encode()
        port = self._serve_tags(payload)
        result, text = self._run_script(
            {"provider": {"srv": {"name": "Ollama",
                                  "options": {"baseURL": f"http://127.0.0.1:{port}/v1"}}}})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        models = json.loads(text)["provider"]["srv"]["models"]
        self.assertEqual(sorted(models), ["e2e-model:latest", "e2e-other:7b"])

    def test_sync_v2_providers_section(self):
        payload = json.dumps({"models": [{"name": "e2e-model:latest"}]}).encode()
        port = self._serve_tags(payload)
        result, text = self._run_script(
            {"providers": {"srv": {"name": "Ollama",
                                   "settings": {"baseURL": f"http://127.0.0.1:{port}/v1"}}}})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        models = json.loads(text)["providers"]["srv"]["models"]
        self.assertEqual(sorted(models), ["e2e-model:latest"])
        self.assertEqual(models["e2e-model:latest"],
                         {"modelID": "e2e-model:latest",
                          "name": "e2e-model:latest"})
