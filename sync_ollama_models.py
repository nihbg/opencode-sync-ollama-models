"""Sync the models of each Ollama provider in opencode.json with the models
installed on the corresponding Ollama server (GET <base>/api/tags).

Supports both config layouts: the V1 "provider" section (options.baseURL,
entries with bare "context"/"output") and the V2 "providers" section
(settings.baseURL, entries with "modelID"/"limit"). New entries are written
in the shape of the section they belong to."""

import argparse
import datetime
import json
import math
import re
import shutil
import sys
import urllib.request
from pathlib import Path


def server_base(base_url: str) -> str:
    """Return the Ollama server root for a provider base URL (e.g. .../v1)."""
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")].rstrip("/")
    return base


def tags_url(base_url: str) -> str:
    """Return the Ollama /api/tags URL for a provider base URL (e.g. .../v1)."""
    return server_base(base_url) + "/api/tags"


def fetch_model_names(base_url: str, timeout: float) -> list:
    """Return the sorted list of model names reported by an Ollama server."""
    req = urllib.request.Request(tags_url(base_url))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    return sorted(m["name"] for m in data.get("models", [])
                  if isinstance(m, dict) and m.get("name"))


def show_context(base_url: str, name: str, timeout: float):
    """Return the context length for one model via POST /api/show.

    Preference order:
    1. serving_context_length (newer API builds report the served context);
    2. the Modelfile's num_ctx parameter (what "ollama show --modelfile"
       prints; the served context on API builds that lack field 1). Ollama
       renders some large values as floats in scientific notation
       (e.g. 1.048576e+06 for 1M); those are normalized back to int;
    3. the model file's maximum (model_info.<arch>.context_length, also
       accepting the legacy "modelinfo" spelling).
    Returns None when the server reports no context information at all.
    """
    req = urllib.request.Request(
        server_base(base_url) + "/api/show",
        data=json.dumps({"name": name}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())

    served = data.get("serving_context_length")
    if isinstance(served, int) and served > 0:
        return served

    m = re.search(r"\bnum_ctx\s+(\S+)", data.get("parameters") or "")
    if m:
        try:
            value = float(m.group(1))
        except ValueError:
            value = None
        if value is not None and math.isfinite(value) and value > 0:
            return int(value)

    model_info = data.get("model_info") or data.get("modelinfo") or {}
    lengths = [v for k, v in model_info.items()
               if str(k).endswith(".context_length")
               and isinstance(v, int) and v > 0]
    return max(lengths) if lengths else None


def find_ollama_providers(config: dict) -> list:
    """Return (section, provider_key) pairs for Ollama providers.

    Sections are the top-level config keys searched: "provider" (V1 layout)
    and "providers" (V2 layout). A provider qualifies when its value is a
    dict whose "name" is "Ollama".
    """
    found = []
    for section in ("provider", "providers"):
        providers = config.get(section)
        if isinstance(providers, dict):
            found.extend((section, key) for key, value in providers.items()
                        if isinstance(value, dict)
                        and value.get("name") == "Ollama")
    return found


def sync_provider(config: dict, provider_key: str, server_names: list,
                  keep_missing: bool, contexts: dict = None,
                  section: str = "provider") -> dict:
    """Mirror server_names into the provider's models map, in place.

    section names the top-level config key holding the provider ("provider"
    for V1 layouts, "providers" for V2). Added entries take the shape of
    their section: V1 writes {"name", "context"?}, V2 writes
    {"modelID", "name", "limit": {"context"}?}. Existing entries are
    preserved value-for-value; models reported by the server that are absent
    from the config are added; entries no longer on the server are removed
    unless keep_missing is set.
    Returns a summary dict: {"added": added names, "removed": keys actually
    deleted (empty when keep_missing), "kept": pre-existing entries that
    survived}.
    """
    models = config[section][provider_key].setdefault("models", {})
    v2 = section == "providers"
    server_set = set(server_names)
    pre_existing = set(models)

    removed = []
    if not keep_missing:
        removed = sorted(k for k in models if k not in server_set)
        for key in removed:
            del models[key]

    added = [n for n in server_names if n not in models]
    for name in added:
        if v2:
            entry = {"modelID": name, "name": name}
            if contexts and name in contexts:
                entry["limit"] = {"context": contexts[name]}
        else:
            entry = {"name": name}
            if contexts and name in contexts:
                entry["context"] = contexts[name]
        models[name] = entry

    kept = sum(1 for k in pre_existing if k in models)
    return {"added": added, "removed": removed, "kept": kept}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync opencode.json Ollama provider model lists with the "
                    "models installed on each Ollama server.")
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parent / "opencode.json",
                        help="path to opencode.json (default: next to this script)")
    parser.add_argument("--keep-missing", action="store_true",
                        help="keep configured models that the server no longer lists")
    parser.add_argument("--dry-run", action="store_true",
                        help="print what would change; write nothing")
    parser.add_argument("--timeout", type=float, default=10.0,
                        help="per-request timeout in seconds (default: 10)")
    args = parser.parse_args(argv)

    try:
        with open(args.config, encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"error: cannot read config {args.config}: {exc}", file=sys.stderr)
        return 2

    providers = find_ollama_providers(config)
    if not providers:
        print("warning: no provider named 'Ollama' found; nothing to do")
        return 0

    attempted = failed = 0
    for section, key in providers:
        provider = config[section][key]
        base_url = (provider.get("options", {}).get("baseURL")
                    or provider.get("settings", {}).get("baseURL"))
        if not base_url:
            print(f"warning: provider '{key}' has no options.baseURL or "
                  f"settings.baseURL; skipped")
            continue
        attempted += 1
        try:
            names = fetch_model_names(base_url, args.timeout)
            existing = provider.get("models", {})
            contexts = {}
            for name in names:
                if name in existing:
                    continue
                try:
                    ctx = show_context(base_url, name, args.timeout)
                except Exception as exc:
                    print(f"warning: '{key}' model '{name}': "
                          f"context lookup failed: {exc}", file=sys.stderr)
                    continue
                if ctx:
                    contexts[name] = ctx
            summary = sync_provider(config, key, names, args.keep_missing,
                                    contexts=contexts, section=section)
        except Exception as exc:
            failed += 1
            print(f"error: '{key}' ({base_url}): {exc}", file=sys.stderr)
            continue
        print(f"{key}: added {len(summary['added'])}, "
              f"removed {len(summary['removed'])}, kept {summary['kept']}")
        for name in summary["added"]:
            print(f"  + {name}")
        for name in summary["removed"]:
            print(f"  - {name}")

    if not args.dry_run and attempted > failed:
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = args.config.with_name(f"{args.config.name}.bak.{stamp}")
        shutil.copy2(args.config, backup)
        with open(args.config, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
            f.write("\n")
        print(f"backup written: {backup}")

    return 1 if attempted and attempted == failed else 0


if __name__ == "__main__":
    sys.exit(main())
