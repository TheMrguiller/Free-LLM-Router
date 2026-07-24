# SiliconFlow (`siliconflow`)

## Free access

After **identity verification**, specific models are published at zero cost with fixed account-level limits. The router intersects the live `/models` catalog with an official snapshot. Evidence: [SiliconFlow rate limits](https://docs.siliconflow.cn/en/userguide/rate-limits/rate-limit-and-upgradation).

## 1. Get credentials

- Sign up at [cloud.siliconflow.cn](https://cloud.siliconflow.cn/) (or the current SiliconFlow console).
- Complete **identity verification** in the vendor console.
- Create an API key after verification is approved.

## 2. Enable in TOML

```toml
[providers.siliconflow]
enabled = true
default_model = "Qwen/Qwen2.5-7B-Instruct"

[providers.siliconflow.options]
# Free models require account identity verification.
identity_verified_confirmed = false
```

Set `identity_verified_confirmed = true` after verification succeeds.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set siliconflow --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider siliconflow
```

Keys go to `siliconflow.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models siliconflow --refresh
free-llm --config ./my-free-llm.toml find 'Qwen2.5'
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model siliconflow:Qwen/Qwen2.5-7B-Instruct
```

Excluded from `auto` by default.

## Notes

- **Required option:** `identity_verified_confirmed`.
- Limits apply per **account**, not per API key.
- `/models` has no price field — only snapshot-intersected IDs are free routes.
- Absence of a `Pro/` prefix alone does not prove a model is free.
