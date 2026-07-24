from __future__ import annotations

import json
import subprocess
import sys
from io import StringIO
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

import free_llm_router.cli as cli
from free_llm_router.cli import _jsonable
from free_llm_router.types import (
    ChatResponse,
    DiscoverySource,
    FreeStatus,
    FreeTierInfo,
    FreeTierKind,
    ModelInfo,
    StreamChunk,
    Usage,
)


class _FakeStreamingClient:
    @staticmethod
    def from_file(path: Path) -> _FakeStreamingClient:
        assert Path(path).name == "config.toml"
        return _FakeStreamingClient()

    def __enter__(self) -> _FakeStreamingClient:
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def stream_chat(self, *args: Any, **kwargs: Any) -> tuple[StreamChunk, ...]:
        return (
            StreamChunk(
                provider="openrouter",
                model="free-model",
                delta="hola",
                raw=MappingProxyType({"secret": "must-not-appear"}),
            ),
            StreamChunk(
                provider="openrouter",
                model="free-model",
                delta=" mundo",
                finish_reason="stop",
                usage=Usage(total_tokens=3),
            ),
        )


def test_json_output_omits_dataclass_fields_marked_non_repr() -> None:
    secret = "successful-response-secret"
    response = ChatResponse(
        provider="openrouter",
        model="free-model",
        text="hello",
        finish_reason="stop",
        usage=Usage(total_tokens=1),
        latency_seconds=0.1,
        credential_id="anonymous-fingerprint",
        raw=MappingProxyType({"echoed_api_key": secret}),
    )

    serialized = _jsonable(response)

    assert serialized["provider"] == "openrouter"
    assert serialized["text"] == "hello"
    assert "raw" not in serialized
    assert secret not in str(serialized)


def test_main_providers_json_returns_success(capsys: pytest.CaptureFixture[str]) -> None:
    status = cli.main(["providers", "--json"])

    captured = capsys.readouterr()
    providers = json.loads(captured.out)
    assert status == 0
    assert captured.err == ""
    assert any(item["name"] == "openrouter" for item in providers)
    assert all(item["free_status"] != "paid" for item in providers)


def test_module_entry_point_returns_json() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "free_llm_router", "providers", "--json"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0
    assert completed.stderr == ""
    assert any(item["name"] == "openrouter" for item in json.loads(completed.stdout))


def test_parser_without_subcommand_exits_with_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as raised:
        cli.main([])

    captured = capsys.readouterr()
    assert raised.value.code == 2
    assert "usage:" in captured.err


def test_chat_without_config_returns_error_code(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FREE_LLM_CONFIG", raising=False)

    status = cli.main(["chat", "hola"])

    captured = capsys.readouterr()
    assert status == 2
    assert captured.out == ""
    assert "chat requires --config" in captured.err
    assert "free-llm init" in captured.err


def test_init_writes_starter_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)

    status = cli.main(["init"])

    captured = capsys.readouterr()
    assert status == 0
    assert (tmp_path / "free-llm.toml").is_file()
    assert "wrote" in captured.out
    assert "setup" in captured.out


def test_keys_set_writes_key_file_and_patches_toml(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "free-llm.toml"
    config.write_text(
        "[providers.openrouter]\nenabled = true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "stdin", StringIO("sk-test-openrouter-key\n"))

    status = cli.main(
        [
            "--config",
            str(config),
            "keys",
            "set",
            "openrouter",
            "--stdin",
        ],
    )

    captured = capsys.readouterr()
    assert status == 0
    key_file = tmp_path / "openrouter.keys"
    assert key_file.read_text(encoding="utf-8").strip() == "sk-test-openrouter-key"
    text = config.read_text(encoding="utf-8")
    assert 'api_key_files = ["openrouter.keys"]' in text
    assert "sha256:" in captured.out
    assert "sk-test-openrouter-key" not in captured.out


def test_status_reports_missing_keys_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "free-llm.toml"
    config.write_text(
        """
[providers.openrouter]
enabled = true

[providers.gemini]
enabled = true

[providers.gemini.options]
free_tier_project_confirmed = false
""".strip()
        + "\n",
        encoding="utf-8",
    )

    status = cli.main(["--config", str(config), "status", "--json"])

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert status == 0
    by_name = {row["provider"]: row for row in payload["providers"]}
    assert by_name["openrouter"]["ready"] is False
    assert by_name["openrouter"]["keys"] == 0
    assert "api_key" in captured.out or by_name["openrouter"]["needs_keys"] is True
    assert "free_tier_project_confirmed" in by_name["gemini"]["missing_confirms"]


def test_keys_set_confirm_enables_required_flags(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "free-llm.toml"
    config.write_text("[providers.gemini]\nenabled = true\n", encoding="utf-8")
    monkeypatch.setattr(sys, "stdin", StringIO("gemini-test-key\n"))

    status = cli.main(
        ["--config", str(config), "keys", "set", "gemini", "--stdin", "--confirm"]
    )

    assert status == 0
    text = config.read_text(encoding="utf-8")
    assert "free_tier_project_confirmed = true" in text
    assert (tmp_path / "gemini.keys").read_text(encoding="utf-8").strip() == "gemini-test-key"


def test_model_query_filter_and_find_availability(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class _FakeModelsClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.catalog_errors: dict[str, str] = {}

        def __enter__(self) -> _FakeModelsClient:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def list_free_models(self, *args: Any, **kwargs: Any) -> tuple[ModelInfo, ...]:
            tier = FreeTierInfo(
                status=FreeStatus.VERIFIED_FREE,
                kind=FreeTierKind.ALWAYS_FREE_MODELS,
                source=DiscoverySource.PROVIDER_API,
                evidence_url="https://example.test",
                verified_at="2026-07-23",
            )
            return (
                ModelInfo(
                    provider="openrouter",
                    id="meta-llama/free",
                    name="Llama Free",
                    free_tier=tier,
                ),
                ModelInfo(
                    provider="gemini",
                    id="gemini-2.5-flash-lite",
                    name="Flash Lite",
                    free_tier=tier,
                ),
            )

    monkeypatch.setattr(cli, "LLMClient", _FakeModelsClient)

    listed = cli.main(["models", "-q", "llama", "--json"])
    listed_out = json.loads(capsys.readouterr().out)
    assert listed == 0
    assert listed_out["count"] == 1
    assert listed_out["models"][0]["id"] == "meta-llama/free"

    found = cli.main(["find", "gemini-2.5-flash-lite", "--json"])
    found_out = json.loads(capsys.readouterr().out)
    assert found == 0
    assert found_out["available"] is True

    missing = cli.main(["find", "definitely-missing-model-xyz", "--json"])
    missing_out = json.loads(capsys.readouterr().out)
    assert missing == 1
    assert missing_out["available"] is False


def test_stream_json_emits_one_redacted_object_per_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "LLMClient", _FakeStreamingClient)

    status = cli.main(
        [
            "--config",
            "config.toml",
            "chat",
            "hola",
            "--model",
            "openrouter:free-model",
            "--stream",
            "--json",
        ]
    )

    captured = capsys.readouterr()
    records = [json.loads(line) for line in captured.out.splitlines()]
    assert status == 0
    assert captured.err == ""
    assert [record["delta"] for record in records] == ["hola", " mundo"]
    assert records[-1]["finish_reason"] == "stop"
    assert records[-1]["usage"]["total_tokens"] == 3
    assert all("raw" not in record for record in records)
    assert "must-not-appear" not in captured.out
