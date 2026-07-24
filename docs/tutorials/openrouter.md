# OpenRouter (`openrouter`)

## Free access

OpenRouter publishes models whose identifiers end in `:free` with zero input and output price. The meta-model `openrouter/free` delegates to an available free variant. Official evidence: [free model variants](https://openrouter.ai/docs/guides/routing/model-variants/free).

## 1. Get credentials

- Sign up at [openrouter.ai](https://openrouter.ai/).
- Create an API key at [openrouter.ai/keys](https://openrouter.ai/keys).
- Free accounts typically get ~50 requests/day (higher if you have purchased credits).

## 2. Enable in TOML

```toml
[providers.openrouter]
enabled = true
default_model = "openrouter/free"
```

No confirmation flags are required. Automatic routing is enabled by default for this provider.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set openrouter --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider openrouter
```

The key is written to `openrouter.keys` (gitignored). Do not commit it.

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models openrouter --refresh
free-llm --config ./my-free-llm.toml find 'llama'
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model openrouter:openrouter/free
free-llm --config ./my-free-llm.toml chat 'Hello' --model auto --stream
```

`auto` includes OpenRouter without extra flags. Use a specific model with `openrouter:<model-id>` (e.g. `openrouter:meta-llama/llama-3.3-70b-instruct:free`).

## Notes

- Free variants use the `:free` suffix; the adapter filters the live catalog by zero price.
- Quota is per **account**, not per API key — rotating keys does not increase limits.
- `openrouter/free` is a dynamic router, not a stable model name.
