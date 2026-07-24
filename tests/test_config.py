from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from free_llm_router.config import (  # noqa: E402
    ConfigError,
    ProviderConfig,
    ProviderCredential,
    TransportConfig,
    config_from_mapping,
    load_config,
    load_default_config,
    loads_config,
    resolve_config_path,
)


class ConfigTests(unittest.TestCase):
    def test_credential_profiles_resolve_env_and_keep_account_context_per_key(
        self,
    ) -> None:
        config = loads_config(
            """
[providers.cloudflare]

[providers.cloudflare.options]
no_paid_overage_confirmed = true

[[providers.cloudflare.credentials]]
api_key = "env:CF_ACCOUNT_ONE"
quota_group = "account-one"
account_id = "cf-account-one"

[[providers.cloudflare.credentials]]
api_key = "env:CF_ACCOUNT_TWO"
quota_group = "account-two"
account_id = "cf-account-two"
""",
            environ={
                "CF_ACCOUNT_ONE": "secret-one",
                "CF_ACCOUNT_TWO": "secret-two",
            },
        )

        provider = config.provider("cloudflare")
        self.assertEqual(provider.api_keys, ("secret-one", "secret-two"))
        self.assertEqual(
            [credential.options["account_id"] for credential in provider.credentials],
            ["cf-account-one", "cf-account-two"],
        )
        self.assertEqual(
            [credential.quota_group for credential in provider.credentials],
            ["account-one", "account-two"],
        )
        visible = repr(provider) + repr(provider.credentials)
        self.assertNotIn("secret-one", visible)
        self.assertNotIn("secret-two", visible)

    def test_explicit_credential_metadata_replaces_duplicate_plain_key(self) -> None:
        provider = ProviderConfig(
            name="ibm",
            api_keys=("same-key",),
            credentials=(
                ProviderCredential(
                    "same-key",
                    "account",
                    {"project_id": "project-a"},
                ),
            ),
        )
        self.assertEqual(len(provider.credentials), 1)
        self.assertEqual(provider.credentials[0].options["project_id"], "project-a")

    def test_toml_resolves_all_key_sources_relative_to_config(self) -> None:
        secrets = (
            "literal-secret",
            "referenced-secret",
            "referenced-second",
            "file-secret",
            "provider-env-secret",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "keys.txt").write_text(
                "# local accounts\nfile-secret\nliteral-secret\n", encoding="utf-8"
            )
            config_path = root / "router.toml"
            config_path.write_text(
                """
[router]
strategy = "least-loaded"
max_attempts = 5

[transport]
timeout = 12
max_connections = 50
max_keepalive_connections = 10

[providers.openrouter]
api_keys = ["literal-secret", "env:OPENROUTER_ACCOUNTS"]
api_key_files = ["keys.txt"]
default_model = "free-model"
""",
                encoding="utf-8",
            )
            config = load_config(
                config_path,
                environ={
                    "OPENROUTER_ACCOUNTS": '["referenced-secret", "referenced-second"]',
                    "FREE_LLM_OPENROUTER_API_KEYS": "provider-env-secret,literal-secret",
                },
            )

            provider = config.provider("OpenRouter")
            self.assertEqual(provider.api_keys, secrets)
            self.assertEqual(provider.api_key_files, ((root / "keys.txt").resolve(),))
            self.assertEqual(config.router.strategy, "least_loaded")
            self.assertEqual(config.router.max_attempts_per_request, 5)
            self.assertEqual(config.transport.request_timeout_seconds, 12)
            self.assertEqual(config.source, config_path.resolve())
            combined_repr = repr(config) + repr(provider)
            for secret in secrets:
                self.assertNotIn(secret, combined_repr)

    def test_json_and_normalized_provider_environment_name(self) -> None:
        data = {
            "router": {"strategy": "round-robin"},
            "providers": {
                "google-ai-studio": {
                    "api_keys": ["env:PRIMARY"],
                    "custom_provider_option": 42,
                }
            },
        }
        config = loads_config(
            json.dumps(data),
            format="json",
            environ={
                "PRIMARY": "first-key;second-key",
                "FREE_LLM_GOOGLE_AI_STUDIO_API_KEYS": '["second-key", "third-key"]',
            },
        )
        provider = config.provider("GOOGLE-AI-STUDIO")
        self.assertEqual(provider.api_keys, ("first-key", "second-key", "third-key"))
        self.assertEqual(provider.options["custom_provider_option"], 42)

    def test_provider_environment_accepts_json_object(self) -> None:
        config = config_from_mapping(
            {"providers": {"openrouter": {}}},
            environ={"FREE_LLM_OPENROUTER_API_KEYS": '{"api_keys":["first", "second"]}'},
        )
        self.assertEqual(config.provider("openrouter").api_keys, ("first", "second"))

    def test_json_key_file_and_deduplication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "accounts.json").write_text(
                json.dumps({"api_keys": ["one", "two", "one"]}), encoding="utf-8"
            )
            config_path = root / "config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "providers": {
                            "gemini": {
                                "api_keys": ["one"],
                                "api_key_files": ["accounts.json"],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            provider = load_config(config_path, environ={}).provider("gemini")
            self.assertEqual(provider.api_keys, ("one", "two"))

    def test_missing_reference_and_invalid_external_json_do_not_leak_value(self) -> None:
        with self.assertRaises(ConfigError) as missing:
            config_from_mapping(
                {"providers": {"gemini": {"api_keys": ["env:NOT_SET"]}}},
                environ={},
            )
        self.assertIn("NOT_SET", str(missing.exception))

        leaked = '["very-secret", invalid]'
        with self.assertRaises(ConfigError) as invalid:
            config_from_mapping(
                {"providers": {"gemini": {"api_keys": ["env:BROKEN"]}}},
                environ={"BROKEN": leaked},
            )
        self.assertNotIn("very-secret", str(invalid.exception))
        self.assertNotIn(leaked, str(invalid.exception))

    def test_disabled_provider_does_not_resolve_secrets(self) -> None:
        config = config_from_mapping(
            {
                "providers": {
                    "groq": {
                        "enabled": False,
                        "api_keys": ["env:NOT_CONFIGURED"],
                        "api_key_files": ["missing.keys"],
                    }
                }
            },
            environ={"FREE_LLM_GROQ_API_KEYS": "also-ignored"},
        )
        provider = config.provider("groq")
        self.assertFalse(provider.enabled)
        self.assertEqual(provider.api_keys, ())
        self.assertEqual(provider.api_key_files, ())

    def test_automatic_option_must_be_boolean(self) -> None:
        with self.assertRaises(ConfigError):
            config_from_mapping(
                {"providers": {"gemini": {"options": {"automatic": "false"}}}},
                environ={},
            )

    def test_transport_and_router_validation(self) -> None:
        with self.assertRaises(ConfigError):
            config_from_mapping({"router": {"strategy": "random"}, "providers": {}}, environ={})
        with self.assertRaises(ConfigError):
            config_from_mapping(
                {
                    "transport": {
                        "max_connections": 2,
                        "max_keepalive_connections": 3,
                    },
                    "providers": {},
                },
                environ={},
            )
        for invalid in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ConfigError):
                config_from_mapping(
                    {
                        "transport": {"request_timeout_seconds": invalid},
                        "providers": {},
                    },
                    environ={},
                )

    def test_http_metadata_rejects_control_characters_without_echoing_values(self) -> None:
        secret = "do-not-echo"
        invalid_factories = (
            lambda: ProviderConfig(name="openrouter", api_keys=(f"{secret}\nInjected",)),
            lambda: ProviderConfig(
                name="openrouter", headers={"X-Test": f"{secret}\r\nInjected: yes"}
            ),
            lambda: ProviderConfig(name="openrouter", headers={"Bad Header": secret}),
            lambda: ProviderConfig(name="openrouter", base_url=f"https://example.com\n{secret}"),
            lambda: TransportConfig(user_agent=f"router\r\nX-Secret: {secret}"),
            lambda: TransportConfig(proxy=f"https://example.com\n{secret}"),
        )
        for factory in invalid_factories:
            with self.subTest(factory=factory), self.assertRaises(ConfigError) as caught:
                factory()
            self.assertNotIn(secret, str(caught.exception))

    def test_api_key_files_does_not_accept_one_string_as_many_paths(self) -> None:
        with self.assertRaisesRegex(ConfigError, "api_key_files"):
            ProviderConfig(name="openrouter", api_key_files=("keys.txt"))  # type: ignore[arg-type]

    def test_provider_headers_reject_authority_and_hop_by_hop_fields(self) -> None:
        secret = "must-not-be-echoed"
        reserved = (
            "Host",
            "Content-Length",
            "Connection",
            "Keep-Alive",
            "Proxy-Authenticate",
            "Proxy-Authorization",
            "TE",
            "Trailer",
            "Transfer-Encoding",
            "Upgrade",
        )
        for header in reserved:
            with self.subTest(header=header), self.assertRaises(ConfigError) as caught:
                ProviderConfig(name="openrouter", headers={header: secret})
            self.assertNotIn(secret, str(caught.exception))

    def test_http_metadata_rejects_all_controls_and_invalid_unicode(self) -> None:
        invalid_factories = (
            lambda: ProviderConfig(name="openrouter", api_keys=("bad\tkey",)),
            lambda: ProviderConfig(name="openrouter", api_keys=("bad\ud800key",)),
            lambda: ProviderConfig(name="openrouter", api_keys=("non-ascii-é",)),
            lambda: ProviderConfig(name="openrouter", headers={"X-Test": "bad\x1fvalue"}),
            lambda: ProviderConfig(name="openrouter", headers={"X-Test": "non-ascii-é"}),
            lambda: ProviderConfig(name="openrouter", default_model="bad\ud800model"),
            lambda: ProviderConfig(name="openrouter", quota_group="bad\x7fgroup"),
            lambda: TransportConfig(user_agent="bad\ud800agent"),
            lambda: TransportConfig(user_agent="non-ascii-é"),
            lambda: TransportConfig(proxy="https://bad\ud800.example"),
        )
        for factory in invalid_factories:
            with self.subTest(factory=factory), self.assertRaises(ConfigError):
                factory()

    def test_provider_url_model_and_quota_group_are_trimmed(self) -> None:
        config = ProviderConfig(
            name=" openrouter ",
            base_url=" https://example.com/v1 ",
            default_model=" model ",
            quota_group=" account ",
        )
        self.assertEqual(config.name, "openrouter")
        self.assertEqual(config.base_url, "https://example.com/v1")
        self.assertEqual(config.default_model, "model")
        self.assertEqual(config.quota_group, "account")

    def test_resolve_and_load_default_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = resolve_config_path(cwd=root, environ={})
            self.assertIsNone(missing)
            with self.assertRaises(ConfigError):
                load_default_config(cwd=root, environ={})

            path = root / "free-llm.toml"
            path.write_text("[providers.openrouter]\nenabled = true\n", encoding="utf-8")
            resolved = resolve_config_path(cwd=root, environ={})
            self.assertEqual(resolved, path.resolve())
            loaded = load_default_config(cwd=root, environ={})
            self.assertIn("openrouter", loaded.providers)


if __name__ == "__main__":
    unittest.main()
