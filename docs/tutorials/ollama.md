# Ollama (`ollama`)

## Free access

**Local:** run models on your machine — no API key, no provider quota (limits are your hardware). **Cloud:** Ollama Cloud includes models on the Free plan with session/weekly GPU-time limits; Pro/Max may bill overage. Evidence: [Ollama pricing](https://ollama.com/pricing).

## 1. Get credentials

### Local (recommended for beginners)

- Install [Ollama](https://ollama.com/download).
- Start the daemon: `ollama serve` (or use the desktop app).
- Pull a model: `ollama pull gpt-oss:20b` (or any chat-capable model).
- **No API key** is needed for `http://localhost:11434`.

### Cloud

- Sign up at [ollama.com](https://ollama.com/).
- Create a Cloud API key in the Ollama vendor console.
- Stay on the **Free** plan unless you accept possible extra-usage charges on Pro/Max.

## 2. Enable in TOML

### Local

```toml
[providers.ollama]
enabled = true
base_url = "http://localhost:11434"
default_model = "gpt-oss:20b"
```

No options or keys required. Local loopback enters `auto` automatically.

### Cloud

```toml
[providers.ollama]
enabled = true
base_url = "https://ollama.com"
default_model = "gpt-oss:20b"

[providers.ollama.options]
# Set true only on Free plan with no extra-usage balance at risk.
no_extra_usage_confirmed = false
```

## 3. Store the key safely

Local: skip this step.

Cloud:

```bash
free-llm --config ./my-free-llm.toml keys set ollama --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider ollama
```

Cloud keys go to `ollama.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models ollama --refresh
free-llm --config ./my-free-llm.toml find 'gpt-oss'
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model ollama:gpt-oss:20b
free-llm --config ./my-free-llm.toml chat 'Hello' --model auto   # local only
```

Cloud requires `no_extra_usage_confirmed = true` and is excluded from `auto` by default.

## Notes

- **Cloud required option:** `no_extra_usage_confirmed`.
- Local and Cloud are separate routes — a model installed locally does not imply Cloud availability.
- Only models with the `completion` capability are advertised as chat routes.
