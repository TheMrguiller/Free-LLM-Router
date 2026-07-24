# Free LLM Router

Use free-tier LLM APIs from one Python library / CLI: configure providers safely,
list free models, check if a model is available, and chat with automatic failover.

- **Python 3.11+**
- Status: `0.1.0` (alpha) — registry verified **23 July 2026**
- Quotas change; dated evidence expires and models become `UNKNOWN` until refreshed

## Table of contents

1. [Install](#install)
2. [5-minute setup](#5-minute-setup)
3. [Configuration](#configuration)
4. [CLI cheat sheet](#cli-cheat-sheet)
5. [Use from Python](#use-from-python)
6. [Providers](#providers)
7. [Safety rules (short)](#safety-rules-short)
8. [Docs](#docs)
9. [Development](#development)

---

## Install

From a local checkout:

```bash
python -m pip install -e '.[speed]'
```

For development (tests, lint, types):

```bash
python -m pip install -e '.[dev,speed]'
```

| Extra | What it adds |
|---|---|
| *(none)* | Core router (`httpx`) |
| `speed` | Optional `orjson` |
| `dev` | `pytest`, `ruff`, `mypy` |

Check the CLI:

```bash
free-llm providers
# or: python -m free_llm_router providers
```

---

## 5-minute setup

Goal: your TOML describes **which** providers are on; secrets live in `*.keys`
(or env vars), never committed.

```bash
# 1. Create a config file (copies the example when available)
free-llm init --path ./my-free-llm.toml

# 2. Edit the TOML: set enabled = true only for providers you will use
#    (see examples/free-llm.example.toml)

# 3. Interactive setup — keys → *.keys, free-tier confirms → TOML options
free-llm --config ./my-free-llm.toml setup

# 4. See what is ready (no secrets printed)
free-llm --config ./my-free-llm.toml status

# 5. Discover free models / search one
free-llm --config ./my-free-llm.toml models --refresh
free-llm --config ./my-free-llm.toml models -q llama
free-llm --config ./my-free-llm.toml find 'gemini-2.5-flash-lite'

# 6. Chat (auto = failover across ready free routes)
free-llm --config ./my-free-llm.toml chat 'Hello' --model auto --stream
```

One provider without the interactive menu:

```bash
free-llm --config ./my-free-llm.toml keys set openrouter --stdin --confirm < key.txt
```

Optional: point every command at the same file with an env var:

```bash
export FREE_LLM_CONFIG=./my-free-llm.toml
free-llm status
free-llm models -q flash
```

**Security defaults**

- Prefer `setup` / `keys set` (writes `openrouter.keys`, etc.; gitignored).
- Or `api_keys = ["env:MY_KEY"]` / `FREE_LLM_<PROVIDER>_API_KEYS`.
- Do not put raw secrets in the TOML you commit.
- `account_id`, `project_id`, and similar IDs stay in the TOML (not secret keys).

Per-provider walkthroughs: [docs/tutorials/](docs/tutorials/README.md).

---

## Configuration

Minimal shape:

```toml
[router]
strategy = "least_loaded"          # or round_robin
max_attempts_per_request = 8
max_attempts_per_provider = 3

[providers.openrouter]
enabled = true
default_model = "openrouter/free"
api_key_files = ["openrouter.keys"]   # created by: free-llm keys set openrouter

[providers.gemini]
enabled = true
default_model = "gemini-2.5-flash-lite"
api_key_files = ["gemini.keys"]

[providers.gemini.options]
# You must confirm in the Google console that the project is free-tier
free_tier_project_confirmed = true
```

### Where keys can come from

| Method | Example |
|---|---|
| CLI | `free-llm keys set gemini` → `gemini.keys` + `api_key_files` |
| Key file | `api_key_files = ["gemini.keys"]` (one key or `env:NAME` per line) |
| Env ref in TOML | `api_keys = ["env:OPENROUTER_KEY"]` |
| Auto env | `FREE_LLM_OPENROUTER_API_KEYS='sk-…'` or JSON array |
| Credential profiles | `[[providers.cloudflare.credentials]]` when each key needs its own `account_id` / `project_id` |

### `quota_group`

Same account / org / project → same `quota_group` (a `429` cools the whole group).  
Independent quotas → omit it or use different names.

### Full example

See [examples/free-llm.example.toml](examples/free-llm.example.toml).

Config is resolved in this order: `--config` → `FREE_LLM_CONFIG` → `./free-llm.toml`.

---

## CLI cheat sheet

```text
free-llm --config PATH.toml <command>

init [--path PATH] [--force]     Create starter TOML
setup [--provider NAME]          Keys + free-tier confirms for enabled providers
status [--json]                  Ready? keys / missing confirms (no secrets)
keys set PROVIDER [--stdin] [--confirm]
keys list [--json]
models [PROVIDER] [-q QUERY] [--refresh] [--include-trials]
find QUERY                       Exit 0 if a free model matches, else 1
chat PROMPT --model auto|provider:model [--stream]
providers | evidence | health
```

Useful patterns:

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models -q 'llama' --refresh
free-llm --config ./my-free-llm.toml find 'openrouter:free'
free-llm --config ./my-free-llm.toml chat 'Summarize monads' --model auto
```

---

## Use from Python

Async (recommended):

```python
import asyncio
from free_llm_router import AsyncLLMClient


async def main() -> None:
    async with AsyncLLMClient.from_default() as client:  # FREE_LLM_CONFIG or ./free-llm.toml
        models = await client.list_free_models()
        print([m.ref for m in models[:10]])

        reply = await client.chat(
            "auto",
            [{"role": "user", "content": "What is a bloom filter?"}],
        )
        print(reply.text, reply.provider, reply.model)


asyncio.run(main())
```

Sync facade (one background event loop for the client lifetime):

```python
from free_llm_router import LLMClient

with LLMClient.from_file("my-free-llm.toml") as client:
    print(client.chat("openrouter:openrouter/free", [{"role": "user", "content": "Hi"}]).text)
```

Trial / paid opt-in (never implicit):

```python
await client.chat("auto", messages, include_trials=True)           # welcome credits
await client.chat("scaleway:…", messages, include_trials=True, allow_paid=True)
```

---

## Providers

| ID | Free access | In `auto`? | Tutorial |
|---|---|---|---|
| `openrouter` | Zero-price / `:free` models | Yes | [tutorial](docs/tutorials/openrouter.md) |
| `gemini` | Recurring free-tier quota | Yes (after confirm) | [tutorial](docs/tutorials/gemini.md) |
| `groq` | Free plan rate limits | Yes (after confirm) | [tutorial](docs/tutorials/groq.md) |
| `llm7` | Rolling 24h free token | Yes (after confirm) | [tutorial](docs/tutorials/llm7.md) |
| `zai` | Flash models at price zero | Yes | [tutorial](docs/tutorials/zai.md) |
| `ollama` | Local free; Cloud conditional | Local yes / Cloud no | [tutorial](docs/tutorials/ollama.md) |
| `mistral` | Free mode (eval) | No by default | [tutorial](docs/tutorials/mistral.md) |
| `cloudflare` | 10k neurons/day | No by default | [tutorial](docs/tutorials/cloudflare.md) |
| `vercel` | Monthly credit | Opt-in | [tutorial](docs/tutorials/vercel.md) |
| `huggingface` | Small monthly credit | Opt-in | [tutorial](docs/tutorials/huggingface.md) |
| `modelscope` | Daily non-commercial quota | Opt-in | [tutorial](docs/tutorials/modelscope.md) |
| `siliconflow` | Specific zero-cost models | Opt-in | [tutorial](docs/tutorials/siliconflow.md) |
| `ibm` | Lite plan token quota | Opt-in | [tutorial](docs/tutorials/ibm.md) |
| `cerebras` | Trial credit | `include_trials` | [tutorial](docs/tutorials/cerebras.md) |
| `cohere` | Evaluation key | `include_trials` | [tutorial](docs/tutorials/cohere.md) |
| `nvidia` | Developer access | `include_trials` | [tutorial](docs/tutorials/nvidia.md) |
| `fireworks` | $1 trial | `include_trials` | [tutorial](docs/tutorials/fireworks.md) |
| `ai21` | $10 / 3 months trial | `include_trials` | [tutorial](docs/tutorials/ai21.md) |
| `dashscope` | Welcome quota | `include_trials` | [tutorial](docs/tutorials/dashscope.md) |
| `scaleway` | 1M tokens then bills | trials + `allow_paid` | [tutorial](docs/tutorials/scaleway.md) |
| `sambanova` | Paid | only with `allow_paid` | [tutorial](docs/tutorials/sambanova.md) |
| `deepseek` | Direct API paid | no | [tutorial](docs/tutorials/deepseek.md) |

Full matrix and sources: [docs/providers.md](docs/providers.md).

---

## Safety rules (short)

1. Confirm flags (`*_confirmed`) are **your** attestation from the vendor console — the library does not scrape billing.
2. `auto` never silently uses trials or paid APIs.
3. Enable spend limits in every vendor console you use.
4. Custom `base_url` does not inherit free evidence; needs explicit confirmation + usually `allow_paid`.

Details: [docs/architecture.md](docs/architecture.md).

---

## Docs

| Doc | Contents |
|---|---|
| [docs/tutorials/](docs/tutorials/README.md) | Mini setup guides per provider |
| [docs/providers.md](docs/providers.md) | Free-tier research matrix + links |
| [docs/architecture.md](docs/architecture.md) | How routing, keys, and adapters work |
| [examples/free-llm.example.toml](examples/free-llm.example.toml) | Full config template |

---

## Development

```bash
python -m pip install -e '.[dev,speed]'
pytest -q
ruff check src tests
mypy src
```

GitHub Actions runs the same checks on every push/PR (Python 3.11–3.13). Live
vendor probes are **not** part of that job (they need network and can flake);
run them locally or via **Actions → CI → Run workflow**:

```bash
FREE_LLM_LIVE_TESTS=1 pytest -q tests/test_live_free_tiers.py
```

Local caches (`build/`, `dist/`, `.mypy_cache/`, …) are gitignored and safe to delete.

MIT license.
