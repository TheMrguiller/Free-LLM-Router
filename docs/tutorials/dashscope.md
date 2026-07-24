# Alibaba Model Studio / DashScope (`dashscope`)

## Free access

New users receive **time-limited per-model promotional quotas**. You must enable **Free Quota Only** in the console — otherwise calls become billable after quota exhaustion. Evidence: [Model Studio free quota](https://www.alibabacloud.com/help/en/model-studio/new-free-quota).

## 1. Get credentials

- Create an Alibaba Cloud account at [alibabacloud.com](https://www.alibabacloud.com/).
- Activate **Model Studio / DashScope** in the regional vendor console.
- Enable **Free Quota Only** mode before making API calls.
- Create an API key in the DashScope console.
- Note your regional compatible-mode base URL (registry default targets Singapore trial endpoint).

## 2. Enable in TOML

```toml
[providers.dashscope]
enabled = true
default_model = "qwen3.7-plus"

[providers.dashscope.options]
# Set true only after enabling Free Quota Only in the console.
free_quota_only_confirmed = false
```

Set `free_quota_only_confirmed = true` only after enabling Free Quota Only.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set dashscope --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider dashscope
```

Keys go to `dashscope.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models dashscope --refresh
free-llm --config ./my-free-llm.toml find 'qwen' --include-trials
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model dashscope:qwen3.7-plus --include-trials
```

Requires `--include-trials`. Free DeepSeek variants may appear in the snapshot (e.g. `deepseek-v3.2`).

## Notes

- **Required option:** `free_quota_only_confirmed`.
- Marked **non_production** — quotas expire per model and region.
- No general OpenAI-compatible `/models` catalog — uses a dated official snapshot.
- **Automatic routing:** `false`.
