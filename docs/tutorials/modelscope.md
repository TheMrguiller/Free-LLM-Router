# ModelScope API-Inference (`modelscope`)

## Free access

Verified users get a **daily call quota** (typically 2,000 calls/day) for non-commercial, non-production use. Requires Alibaba Cloud linkage and real-name verification. Evidence: [API-Inference limits](https://www.modelscope.cn/docs/model-service/API-Inference/limits).

## 1. Get credentials

- Register at [modelscope.cn](https://www.modelscope.cn/).
- Complete identity verification and link an Alibaba Cloud account.
- Create an API token in the ModelScope vendor console.
- Read and accept the non-commercial / non-production terms.

## 2. Enable in TOML

```toml
[providers.modelscope]
enabled = true
default_model = "Qwen/Qwen3.5-35B-A3B"

[providers.modelscope.options]
# API-Inference is non-commercial / non-production only.
non_commercial_use_confirmed = false
```

Set `non_commercial_use_confirmed = true` only after accepting the service terms.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set modelscope --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider modelscope
```

Keys go to `modelscope.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models modelscope --refresh
free-llm --config ./my-free-llm.toml find 'Qwen'
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model modelscope:Qwen/Qwen3.5-35B-A3B
```

Excluded from `auto` by default. Specify the provider explicitly.

## Notes

- **Required option:** `non_commercial_use_confirmed`.
- Marked **non_production** — not for production workloads.
- Discovery uses a dated official snapshot; model availability is dynamic.
- Free DeepSeek models may be available here when the direct DeepSeek API is paid.
