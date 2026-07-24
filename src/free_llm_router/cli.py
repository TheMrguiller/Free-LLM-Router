"""Small dependency-free command line interface for Free LLM Router."""

from __future__ import annotations

import argparse
import getpass
import json
import re
import sys
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import date
from pathlib import Path
from typing import Any

from .client import LLMClient
from .config import FreeLLMConfig, ProviderConfig, load_config, resolve_config_path
from .errors import FreeLLMError, UnknownProviderError
from .keys import fingerprint_key
from .registry import ProviderSpec, get_provider_spec, list_provider_specs, load_registry
from .types import ModelInfo


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="free-llm",
        description=(
            "Configure free-tier LLM providers from a TOML file, discover free "
            "models, and route chat requests. Secrets stay in *.keys / env, not "
            "in the committed config."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Your TOML/JSON config (or FREE_LLM_CONFIG / ./free-llm.toml).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init = subparsers.add_parser("init", help="Create a starter free-llm.toml.")
    init.add_argument(
        "--path",
        type=Path,
        default=Path("free-llm.toml"),
        help="Destination path (default: ./free-llm.toml).",
    )
    init.add_argument("--force", action="store_true", help="Overwrite an existing file.")

    setup = subparsers.add_parser(
        "setup",
        help=(
            "Walk enabled providers in your TOML: store missing API keys in "
            "*.keys files and confirm free-tier safety options interactively."
        ),
    )
    setup.add_argument(
        "--provider",
        action="append",
        dest="providers",
        help="Limit setup to one provider (repeatable).",
    )
    setup.add_argument(
        "--keys-only",
        action="store_true",
        help="Only prompt for missing API keys.",
    )
    setup.add_argument(
        "--confirms-only",
        action="store_true",
        help="Only prompt for missing *_confirmed safety options.",
    )

    status = subparsers.add_parser(
        "status",
        help="Show which configured providers are ready (keys + confirms), without secrets.",
    )
    status.add_argument("--json", action="store_true")

    keys = subparsers.add_parser(
        "keys",
        help="Add or list API keys without putting secrets in the TOML file.",
    )
    keys_sub = keys.add_subparsers(dest="keys_command", required=True)
    keys_set = keys_sub.add_parser(
        "set",
        help="Append a key to PROVIDER.keys and wire api_key_files in the config.",
    )
    keys_set.add_argument("provider", help="Provider name, e.g. openrouter or gemini.")
    keys_set.add_argument(
        "api_key",
        nargs="?",
        help="API key value. Prefer omitting this and typing/pasting privately.",
    )
    keys_set.add_argument(
        "--stdin",
        action="store_true",
        help="Read the key from stdin (trailing newline stripped).",
    )
    keys_set.add_argument(
        "--confirm-option",
        action="append",
        default=[],
        metavar="NAME",
        help=(
            "Set providers.<name>.options.NAME = true "
            "(repeatable; e.g. free_tier_project_confirmed)."
        ),
    )
    keys_set.add_argument(
        "--confirm",
        action="store_true",
        help="Set every required *_confirmed option for this provider to true.",
    )
    keys_list = keys_sub.add_parser(
        "list",
        help="Show anonymous fingerprints for configured keys.",
    )
    keys_list.add_argument("--json", action="store_true")

    evidence = subparsers.add_parser(
        "evidence",
        help="Show whether dated free-tier evidence is still within its expiry window.",
    )
    evidence.add_argument("--json", action="store_true")
    evidence.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 2 when any non-paid provider evidence has expired.",
    )

    providers = subparsers.add_parser("providers", help="Show the provider registry.")
    providers.add_argument("--include-paid", action="store_true")
    providers.add_argument("--json", action="store_true")

    models = subparsers.add_parser(
        "models",
        help="List free-tier models available through your config (or one provider).",
    )
    models.add_argument("provider", nargs="?", help="Provider name; omit for configured ones.")
    models.add_argument(
        "-q",
        "--query",
        help="Substring filter on provider, model id, name, or provider:model.",
    )
    models.add_argument("--all-providers", action="store_true")
    models.add_argument("--include-trials", action="store_true")
    models.add_argument("--include-paid", action="store_true")
    models.add_argument("--refresh", action="store_true")
    models.add_argument("--strict", action="store_true")
    models.add_argument("--json", action="store_true")

    find = subparsers.add_parser(
        "find",
        help=(
            "Search free models for a name or provider:model. Exit 0 if available, "
            "1 if not found."
        ),
    )
    find.add_argument("query", help="Substring or provider:model to look up.")
    find.add_argument("--provider", help="Limit search to one provider.")
    find.add_argument("--all-providers", action="store_true")
    find.add_argument("--include-trials", action="store_true")
    find.add_argument("--include-paid", action="store_true")
    find.add_argument("--refresh", action="store_true")
    find.add_argument("--json", action="store_true")

    chat = subparsers.add_parser("chat", help="Send one chat request.")
    chat.add_argument("prompt")
    chat.add_argument("--model", default="auto", help="auto or provider:model")
    chat.add_argument("--system")
    chat.add_argument("--provider", action="append", dest="providers")
    chat.add_argument("--temperature", type=float)
    chat.add_argument("--max-tokens", type=int)
    chat.add_argument("--include-trials", action="store_true")
    chat.add_argument("--allow-paid", action="store_true")
    chat.add_argument("--stream", action="store_true")
    chat.add_argument("--json", action="store_true")

    health = subparsers.add_parser("health", help="Show anonymous key-pool state.")
    health.add_argument("--json", action="store_true")
    return parser


def _config_path(argument: Path | None) -> Path | None:
    return resolve_config_path(argument)


def _require_config(path: Path | None, command: str) -> Path:
    if path is None:
        raise ValueError(
            f"{command} requires --config, FREE_LLM_CONFIG, or ./free-llm.toml "
            "(try: free-llm init)"
        )
    return path


def _load_optional(path: Path | None) -> FreeLLMConfig:
    return FreeLLMConfig(providers={}) if path is None else load_config(path)


def _jsonable(value: Any) -> Any:
    if hasattr(value, "as_dict"):
        return _jsonable(value.as_dict())
    if is_dataclass(value):
        return {
            field.name: _jsonable(getattr(value, field.name))
            for field in fields(value)
            if field.repr
        }
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "value"):
        return value.value
    return value


def _print_json(value: Any) -> None:
    print(json.dumps(_jsonable(value), ensure_ascii=False, indent=2, default=str))


def _print_json_line(value: Any) -> None:
    print(
        json.dumps(
            _jsonable(value),
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        ),
        flush=True,
    )


def _example_config_candidates() -> tuple[Path, ...]:
    here = Path(__file__).resolve()
    return (
        here.parents[2] / "examples" / "free-llm.example.toml",
        Path.cwd() / "examples" / "free-llm.example.toml",
    )


_MINIMAL_STARTER = """\
[router]
strategy = "least_loaded"
max_attempts_per_request = 8
max_attempts_per_provider = 3

# Prefer secrets via `free-llm keys set <provider>`, api_key_files, env:NAME,
# or FREE_LLM_<PROVIDER>_API_KEYS. Do not commit this file with real keys.

[providers.openrouter]
enabled = true
default_model = "openrouter/free"

[providers.gemini]
enabled = true
default_model = "gemini-2.5-flash-lite"

[providers.gemini.options]
# Set true only after confirming the Google AI Studio / Cloud project is free-tier.
free_tier_project_confirmed = false
"""


def _starter_config_text() -> str:
    for candidate in _example_config_candidates():
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    return _MINIMAL_STARTER


def _init_command(args: argparse.Namespace) -> int:
    destination = args.path.expanduser()
    if destination.exists() and not args.force:
        raise ValueError(f"{destination} already exists (pass --force to overwrite)")
    destination.write_text(_starter_config_text(), encoding="utf-8")
    print(f"wrote {destination}")
    print(f"next: free-llm --config {destination} setup")
    print(f"      free-llm --config {destination} models -q llama")
    print(f"      free-llm --config {destination} find openrouter:free")
    return 0


def _read_secret_for_provider(
    provider: str,
    *,
    stdin: bool = False,
    api_key: str | None = None,
) -> str:
    if stdin:
        secret = sys.stdin.read()
    elif api_key is not None:
        secret = api_key
        print(
            "warning: prefer omitting the key argument so it does not linger in shell history",
            file=sys.stderr,
        )
    elif sys.stdin.isatty():
        secret = getpass.getpass(f"{provider} API key: ")
    else:
        secret = sys.stdin.read()
    secret = secret.strip()
    if not secret:
        raise ValueError("API key must be a non-empty string")
    if any(ord(character) < 0x20 or ord(character) == 0x7F for character in secret):
        raise ValueError("API key contains invalid control characters")
    try:
        secret.encode("ascii")
    except UnicodeEncodeError as error:
        raise ValueError("API key must contain only valid ASCII characters") from error
    return secret


def _read_secret(args: argparse.Namespace) -> str:
    return _read_secret_for_provider(
        args.provider,
        stdin=bool(args.stdin),
        api_key=args.api_key,
    )


def _prompt_yes_no(question: str, *, default: bool = False) -> bool:
    if not sys.stdin.isatty():
        return default
    suffix = " [Y/n] " if default else " [y/N] "
    try:
        answer = input(question + suffix).strip().lower()
    except EOFError:
        return default
    if not answer:
        return default
    return answer in {"y", "yes"}


def _provider_needs_api_keys(spec: ProviderSpec) -> bool:
    return spec.name != "ollama"


def _option_is_set(provider: ProviderConfig, name: str) -> bool:
    value = provider.options.get(name)
    if value is True or (isinstance(value, str) and value.strip()):
        return True
    for credential in provider.credentials:
        cred_value = credential.options.get(name)
        if cred_value is True or (isinstance(cred_value, str) and str(cred_value).strip()):
            return True
    return False


def _missing_required_options(spec: ProviderSpec, provider: ProviderConfig) -> tuple[str, ...]:
    return tuple(option for option in spec.required_options if not _option_is_set(provider, option))


def _confirm_option_names(spec: ProviderSpec) -> tuple[str, ...]:
    return tuple(option for option in spec.required_options if option.endswith("_confirmed"))


def _provider_readiness(config: FreeLLMConfig) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, provider in config.providers.items():
        try:
            spec = get_provider_spec(name)
        except UnknownProviderError:
            rows.append(
                {
                    "provider": name,
                    "enabled": provider.enabled,
                    "known": False,
                    "ready": False,
                    "keys": len(provider.api_keys),
                    "needs_keys": True,
                    "missing_confirms": [],
                    "missing_manual": [],
                    "note": "unknown provider",
                }
            )
            continue
        needs_keys = _provider_needs_api_keys(spec)
        missing = _missing_required_options(spec, provider)
        missing_confirms = [item for item in missing if item.endswith("_confirmed")]
        missing_manual = [item for item in missing if not item.endswith("_confirmed")]
        has_keys = (not needs_keys) or bool(provider.api_keys)
        ready = bool(provider.enabled and has_keys and not missing)
        rows.append(
            {
                "provider": name,
                "enabled": provider.enabled,
                "known": True,
                "ready": ready,
                "keys": len(provider.api_keys),
                "needs_keys": needs_keys,
                "missing_confirms": missing_confirms,
                "missing_manual": missing_manual,
                "automatic": spec.automatic,
                "free_kind": spec.free_kind.value,
                "note": spec.note,
            }
        )
    return rows


def _store_provider_key(config_path: Path, provider: str, secret: str) -> str:
    """Write/append a key file and ensure the TOML references it. Returns fingerprint."""

    key_file = config_path.parent / f"{provider}.keys"
    relative_name = key_file.name
    fingerprint = fingerprint_key(secret)
    if key_file.exists():
        existing = key_file.read_text(encoding="utf-8")
        if any(line.strip() == secret for line in existing.splitlines()):
            print(f"{provider}: key already present in {key_file.name} ({fingerprint})")
        else:
            with key_file.open("a", encoding="utf-8") as handle:
                if existing and not existing.endswith("\n"):
                    handle.write("\n")
                handle.write(secret + "\n")
            print(f"{provider}: appended key to {key_file.name} ({fingerprint})")
    else:
        key_file.write_text(secret + "\n", encoding="utf-8")
        print(f"{provider}: wrote {key_file.name} ({fingerprint})")

    original = config_path.read_text(encoding="utf-8")
    updated = _ensure_key_file_reference(original, provider, relative_name)
    if updated != original:
        config_path.write_text(updated, encoding="utf-8")
        print(f"{provider}: updated {config_path.name} api_key_files")
    return fingerprint


def _write_confirm_options(config_path: Path, provider: str, options: list[str]) -> None:
    if not options:
        return
    original = config_path.read_text(encoding="utf-8")
    updated = _ensure_confirm_options(original, provider, options)
    if updated != original:
        config_path.write_text(updated, encoding="utf-8")
        print(f"{provider}: set {', '.join(options)} = true in {config_path.name}")


def _model_matches(model: ModelInfo, query: str | None) -> bool:
    if query is None:
        return True
    needle = query.strip().lower()
    if not needle:
        return True
    if ":" in needle:
        provider, remainder = needle.split(":", 1)
        if model.provider.lower() != provider:
            return False
        if not remainder:
            return True
        return remainder in model.id.lower() or remainder in model.name.lower()
    return (
        needle in model.provider.lower()
        or needle in model.id.lower()
        or needle in model.name.lower()
        or needle in model.ref.lower()
    )


def _filter_models(models: tuple[ModelInfo, ...], query: str | None) -> tuple[ModelInfo, ...]:
    return tuple(model for model in models if _model_matches(model, query))


def _print_models_table(models: tuple[ModelInfo, ...]) -> None:
    print(f"{'ref':<48} {'status':<16} {'kind'}")
    for model in models:
        print(
            f"{model.ref:<48} {model.free_tier.status.value:<16} {model.free_tier.kind.value}"
        )


def _status_command(args: argparse.Namespace, path: Path | None) -> int:
    config_path = _require_config(path, "status")
    config = load_config(config_path)
    rows = _provider_readiness(config)
    if args.json:
        _print_json({"config": str(config_path), "providers": rows})
        return 0
    print(f"config: {config_path}")
    print(f"{'provider':<14} {'ready':<6} {'keys':>4} {'auto':<5} missing")
    for row in rows:
        if not row["enabled"]:
            missing = "disabled"
        else:
            parts = []
            if row["needs_keys"] and row["keys"] == 0:
                parts.append("api_key")
            parts.extend(row["missing_confirms"])
            parts.extend(row["missing_manual"])
            missing = ",".join(parts) if parts else "-"
        automatic = str(row.get("automatic", "")).lower() if row["known"] else "?"
        print(
            f"{row['provider']:<14} {str(row['ready']).lower():<6} "
            f"{row['keys']:>4} {automatic:<5} {missing}"
        )
    return 0


def _setup_command(args: argparse.Namespace, path: Path | None) -> int:
    config_path = _require_config(path, "setup")
    if config_path.suffix.lower() not in {".toml", ".tml"}:
        raise ValueError("setup currently supports TOML configuration files only")
    if args.keys_only and args.confirms_only:
        raise ValueError("use only one of --keys-only or --confirms-only")

    selected = {name.strip().lower() for name in (args.providers or []) if name.strip()}
    config = load_config(config_path)
    targets = [
        provider
        for provider in config.enabled_providers
        if not selected or provider.name in selected
    ]
    if not targets:
        raise ValueError("no enabled providers to set up (enable some in the TOML first)")

    print(f"setting up {config_path}")
    print("secrets are written to *.keys next to the config; the TOML only stores paths")
    for provider in targets:
        try:
            spec = get_provider_spec(provider.name)
        except UnknownProviderError as error:
            print(f"{provider.name}: skip ({error})")
            continue
        print(f"\n== {provider.name} ({spec.free_kind.value}) ==")
        if not args.confirms_only and _provider_needs_api_keys(spec) and not provider.api_keys:
            if _prompt_yes_no(f"Add an API key for {provider.name}?", default=True):
                secret = _read_secret_for_provider(provider.name)
                _store_provider_key(config_path, provider.name, secret)
            else:
                print(f"{provider.name}: skipped key entry")
        elif not args.confirms_only and provider.api_keys:
            print(f"{provider.name}: {len(provider.api_keys)} key(s) already configured")

        if not args.keys_only:
            refreshed = load_config(config_path).provider(provider.name)
            missing = _missing_required_options(spec, refreshed)
            confirms = [item for item in missing if item.endswith("_confirmed")]
            manuals = [item for item in missing if not item.endswith("_confirmed")]
            accepted: list[str] = []
            for option in confirms:
                question = (
                    f"Confirm {option} for {provider.name}? "
                    "Only say yes if you verified this in the vendor console"
                )
                if _prompt_yes_no(question, default=False):
                    accepted.append(option)
            _write_confirm_options(config_path, provider.name, accepted)
            for option in manuals:
                print(
                    f"{provider.name}: set {option} manually in the TOML "
                    f"(provider options or [[providers.{provider.name}.credentials]])"
                )

    print("\nDone. Check readiness with:")
    print(f"  free-llm --config {config_path} status")
    print(f"  free-llm --config {config_path} models --refresh")
    return 0


def _provider_section_span(text: str, provider: str) -> tuple[int, int] | None:
    pattern = re.compile(
        rf"^\[providers\.{re.escape(provider)}\][^\n]*\n",
        re.MULTILINE,
    )
    match = pattern.search(text)
    if match is None:
        return None
    start = match.start()
    next_section = re.search(r"^\[", text[match.end() :], re.MULTILINE)
    end = match.end() + (next_section.start() if next_section else len(text) - match.end())
    return start, end


def _ensure_key_file_reference(text: str, provider: str, key_file: str) -> str:
    quoted = json.dumps(key_file)
    span = _provider_section_span(text, provider)
    if span is None:
        block = (
            f"\n[providers.{provider}]\n"
            f"enabled = true\n"
            f"api_key_files = [{quoted}]\n"
        )
        return text.rstrip() + "\n" + block
    start, end = span
    section = text[start:end]
    if re.search(rf'api_key_files\s*=\s*\[[^\]]*{re.escape(key_file)}', section):
        updated = section
    elif re.search(r"api_key_files\s*=", section):
        def _extend(match: re.Match[str]) -> str:
            inner = match.group(1).strip()
            if not inner:
                return f"api_key_files = [{quoted}]"
            return f"api_key_files = [{inner}, {quoted}]"

        updated = re.sub(
            r"api_key_files\s*=\s*\[([^\]]*)\]",
            _extend,
            section,
            count=1,
        )
    else:
        header_end = section.find("\n") + 1
        updated = section[:header_end] + f"api_key_files = [{quoted}]\n" + section[header_end:]
    if "enabled" not in updated:
        header_end = updated.find("\n") + 1
        updated = updated[:header_end] + "enabled = true\n" + updated[header_end:]
    return text[:start] + updated + text[end:]


def _ensure_confirm_options(text: str, provider: str, options: list[str]) -> str:
    if not options:
        return text
    for option in options:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", option):
            raise ValueError(f"invalid option name {option!r}")
    options_header = f"[providers.{provider}.options]"
    if options_header not in text:
        text = text.rstrip() + f"\n\n{options_header}\n"
    for option in options:
        pattern = re.compile(
            rf"(?m)^(\s*{re.escape(option)}\s*=\s*)(true|false)\s*$",
        )
        if pattern.search(text):
            text = pattern.sub(r"\1true", text, count=1)
            continue
        # Insert after the options header.
        text = re.sub(
            rf"(?m)^(\[providers\.{re.escape(provider)}\.options\]\s*)$",
            rf"\1\n{option} = true",
            text,
            count=1,
        )
    return text


def _keys_set_command(args: argparse.Namespace, path: Path | None) -> int:
    provider = args.provider.strip().lower()
    if not provider:
        raise ValueError("provider name must be non-empty")
    try:
        spec = get_provider_spec(provider)
    except FreeLLMError as error:
        raise ValueError(str(error)) from error
    config_path = _require_config(path, "keys set")
    if config_path.suffix.lower() not in {".toml", ".tml"}:
        raise ValueError("keys set currently supports TOML configuration files only")
    secret = _read_secret(args)
    _store_provider_key(config_path, provider, secret)
    confirms = list(args.confirm_option)
    if args.confirm:
        confirms.extend(_confirm_option_names(spec))
    # Preserve order while deduplicating.
    confirms = list(dict.fromkeys(confirms))
    _write_confirm_options(config_path, provider, confirms)
    return 0


def _keys_list_command(args: argparse.Namespace, path: Path | None) -> int:
    config_path = _require_config(path, "keys list")
    config = load_config(config_path)
    rows: list[dict[str, Any]] = []
    for name, provider in config.providers.items():
        fingerprints = [fingerprint_key(key) for key in provider.api_keys]
        rows.append(
            {
                "provider": name,
                "enabled": provider.enabled,
                "keys": len(fingerprints),
                "fingerprints": fingerprints,
                "key_files": [str(item) for item in provider.api_key_files],
            }
        )
    if args.json:
        _print_json(rows)
        return 0
    print(f"{'provider':<14} {'enabled':<8} {'keys':>4} fingerprints")
    for row in rows:
        fingerprints = list(row["fingerprints"])
        prints = ", ".join(fingerprints[:3])
        if len(fingerprints) > 3:
            prints += ", ..."
        print(
            f"{row['provider']:<14} {str(row['enabled']).lower():<8} "
            f"{row['keys']:>4} {prints}"
        )
    return 0


def _evidence_command(args: argparse.Namespace) -> int:
    registry = load_registry()
    today = date.today().isoformat()
    rows = []
    expired = 0
    for spec in list_provider_specs(include_paid=True):
        current = spec.evidence_is_current
        if spec.evidence_expires_at is not None and not current:
            expired += 1
        rows.append(
            {
                "provider": spec.name,
                "free_kind": spec.free_kind.value,
                "free_status": spec.free_status.value,
                "verified_at": registry.verified_at,
                "evidence_expires_at": spec.evidence_expires_at,
                "current": current,
                "evidence_url": spec.evidence_url,
            }
        )
    if args.json:
        _print_json({"today": today, "providers": rows, "expired": expired})
    else:
        print(f"registry verified_at={registry.verified_at} today={today}")
        print(f"{'provider':<14} {'expires':<12} {'current':<8} source")
        for row in rows:
            expires = row["evidence_expires_at"] or "-"
            print(
                f"{row['provider']:<14} {expires:<12} "
                f"{str(row['current']).lower():<8} {row['evidence_url']}"
            )
    if args.strict and expired:
        print(f"error: {expired} provider evidence entries have expired", file=sys.stderr)
        return 2
    return 0


def _providers_command(args: argparse.Namespace) -> int:
    specs = list_provider_specs(include_paid=args.include_paid)
    if args.json:
        _print_json(specs)
        return 0
    print(f"{'provider':<14} {'free tier':<19} {'auto':<5} source")
    for spec in specs:
        print(
            f"{spec.name:<14} {spec.free_kind.value:<19} "
            f"{str(spec.automatic).lower():<5} {spec.evidence_url}"
        )
    return 0


def _models_command(args: argparse.Namespace, path: Path | None) -> int:
    config = _load_optional(path)
    with LLMClient(config) as client:
        models = client.list_free_models(
            args.provider,
            refresh=args.refresh,
            include_trials=args.include_trials,
            include_paid=args.include_paid,
            configured_only=not args.all_providers,
            strict=args.strict,
        )
        models = _filter_models(models, args.query)
        if args.json:
            _print_json(
                {
                    "query": args.query,
                    "count": len(models),
                    "models": models,
                    "errors": dict(client.catalog_errors),
                }
            )
        else:
            if args.query:
                print(f"query: {args.query!r}  matches: {len(models)}")
            _print_models_table(models)
            if not models:
                print("no matching free models", file=sys.stderr)
        for provider, error in client.catalog_errors.items():
            print(f"warning: {provider}: {error}", file=sys.stderr)
    return 0 if models or args.query is None else 1


def _find_command(args: argparse.Namespace, path: Path | None) -> int:
    config = _load_optional(path)
    with LLMClient(config) as client:
        models = client.list_free_models(
            args.provider,
            refresh=args.refresh,
            include_trials=args.include_trials,
            include_paid=args.include_paid,
            configured_only=not args.all_providers,
            strict=False,
        )
        matches = _filter_models(models, args.query)
        available = bool(matches)
        payload = {
            "query": args.query,
            "available": available,
            "count": len(matches),
            "models": matches,
            "errors": dict(client.catalog_errors),
        }
        if args.json:
            _print_json(payload)
        elif available:
            print(f"available: yes ({len(matches)} match(es) for {args.query!r})")
            _print_models_table(matches)
        else:
            print(f"available: no (no free model matched {args.query!r})")
        for provider, error in client.catalog_errors.items():
            print(f"warning: {provider}: {error}", file=sys.stderr)
    return 0 if available else 1


def _chat_command(args: argparse.Namespace, path: Path | None) -> int:
    config_path = _require_config(path, "chat")
    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.prompt})
    kwargs = {
        "providers": args.providers,
        "include_trials": args.include_trials,
        "allow_paid": args.allow_paid,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    with LLMClient.from_file(config_path) as client:
        if args.stream:
            for chunk in client.stream_chat(args.model, messages, **kwargs):
                if args.json:
                    _print_json_line(chunk)
                else:
                    print(chunk.delta, end="", flush=True)
            if not args.json:
                print()
            return 0
        response = client.chat(args.model, messages, **kwargs)
        if args.json:
            _print_json(response)
        else:
            print(response.text)
            print(
                f"[{response.provider}:{response.model}; {response.latency_seconds:.3f}s]",
                file=sys.stderr,
            )
    return 0


def _health_command(args: argparse.Namespace, path: Path | None) -> int:
    config_path = _require_config(path, "health")
    with LLMClient.from_file(config_path) as client:
        health = dict(client.health())
        if args.json:
            _print_json(health)
            return 0
        print(f"{'provider':<14} {'ready':>7} {'cooling':>8} {'disabled':>9} {'in-flight':>9}")
        for name, item in health.items():
            print(
                f"{name:<14} {item.ready_keys:>7} {item.cooling_keys:>8} "
                f"{item.disabled_keys:>9} {item.in_flight:>9}"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    path = _config_path(args.config)
    try:
        if args.command == "init":
            return _init_command(args)
        if args.command == "setup":
            return _setup_command(args, path)
        if args.command == "status":
            return _status_command(args, path)
        if args.command == "keys":
            if args.keys_command == "set":
                return _keys_set_command(args, path)
            if args.keys_command == "list":
                return _keys_list_command(args, path)
        if args.command == "evidence":
            return _evidence_command(args)
        if args.command == "providers":
            return _providers_command(args)
        if args.command == "models":
            return _models_command(args, path)
        if args.command == "find":
            return _find_command(args, path)
        if args.command == "chat":
            return _chat_command(args, path)
        if args.command == "health":
            return _health_command(args, path)
    except (FreeLLMError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
