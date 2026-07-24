# DeepSeek API (`deepseek`)

## Free access

The **direct DeepSeek API** bills per token and returns insufficient-balance errors without prepaid credit. Free access on DeepSeek's web or mobile app does **not** extend to the API. Evidence: [DeepSeek API pricing](https://api-docs.deepseek.com/quick_start/pricing).

## 1. Get credentials (if you still want direct access)

- Sign up at [platform.deepseek.com](https://platform.deepseek.com/) (or the current DeepSeek console).
- Add billing credit — the direct API is paid.
- Create an API key in the vendor console.

For **free** DeepSeek models, skip direct setup and use another provider instead.

## 2. Enable in TOML

```toml
[providers.deepseek]
enabled = false   # keep disabled unless you accept paid usage
```

No free-tier confirmation flags exist. Keeping `enabled = false` is recommended for free routing.

## 3. Store the key safely

Only if you enable paid direct access:

```bash
free-llm --config ./my-free-llm.toml keys set deepseek --confirm
```

Keys go to `deepseek.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models deepseek --refresh
```

## 5. Chat

Direct (paid only):

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model deepseek:<model_id> --allow-paid
```

**Free alternatives** (no DeepSeek provider needed):

```bash
# OpenRouter free variants
free-llm --config ./my-free-llm.toml find 'deepseek'
free-llm --config ./my-free-llm.toml chat 'Hello' --model openrouter:deepseek/deepseek-chat:free

# ModelScope (non-commercial quota, --include-trials)
free-llm --config ./my-free-llm.toml chat 'Hello' --model dashscope:deepseek-v3.2 --include-trials
```

## Notes

- **`free_kind: none`** — excluded from free `auto` routing.
- A DeepSeek model appearing free on OpenRouter or DashScope does not enable the direct adapter.
- Prefer [openrouter.md](openrouter.md) or [modelscope.md](modelscope.md) / [dashscope.md](dashscope.md) for zero-cost DeepSeek access.
