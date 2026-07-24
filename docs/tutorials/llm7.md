# LLM7.io (`llm7`)

## Free access

LLM7 offers a recurring **Free token** with rolling 24-hour limits (requests/sec, per-minute, per-hour, and ~1M tokens/day). Only chat models with `tier=turbo` and `usage_based_only=false` qualify; `pro` models are never selected. Evidence: [LLM7 limits](https://docs.llm7.io/limits).

## 1. Get credentials

- Sign up at [llm7.io](https://llm7.io/) (see [docs.llm7.io](https://docs.llm7.io/) for current signup).
- Obtain a **Free** API token (not a Pro token) from the vendor console.
- Confirm the token is labeled for free-tier usage.

## 2. Enable in TOML

```toml
[providers.llm7]
enabled = true
default_model = "default"

[providers.llm7.options]
# Set true only after confirming you hold Free tokens, not Pro.
free_token_confirmed = false
```

Set `free_token_confirmed = true` after verifying the token type.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set llm7 --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider llm7
```

Keys go to `llm7.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models llm7 --refresh
free-llm --config ./my-free-llm.toml find 'default'
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model llm7:default
free-llm --config ./my-free-llm.toml chat 'Hello' --model auto
```

`auto` includes LLM7 only after `free_token_confirmed = true`.

## Notes

- **Required option:** `free_token_confirmed`.
- Marked **experimental** — catalog and model availability change frequently.
- The adapter never selects `pro` tier or usage-based-only models.
- `default` is a documented selector, not a fixed underlying model.
