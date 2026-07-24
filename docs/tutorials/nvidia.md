# NVIDIA NIM Hosted API (`nvidia`)

## Free access

NVIDIA Developer Program hosted access provides **finite inference credits** for prototyping, research, development, and testing. Limits and enabled models vary by account. Evidence: [NVIDIA NIM](https://developer.nvidia.com/nim).

## 1. Get credentials

- Join the NVIDIA Developer Program at [developer.nvidia.com](https://developer.nvidia.com/).
- Access hosted models via [build.nvidia.com](https://build.nvidia.com/).
- Generate an API key in the NVIDIA vendor console.
- Confirm developer access and remaining credits in your account.

## 2. Enable in TOML

```toml
[providers.nvidia]
enabled = true

[providers.nvidia.options]
developer_access_confirmed = false
```

Set `developer_access_confirmed = true` after verifying access and credits. No default model — pick one from the catalog.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set nvidia --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider nvidia
```

Keys go to `nvidia.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models nvidia --refresh
free-llm --config ./my-free-llm.toml find 'llama' --include-trials
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model nvidia:<model_id> --include-trials
```

Requires `--include-trials`. Never included in `auto`.

## Notes

- **Required option:** `developer_access_confirmed`.
- Marked **experimental** and **non_production**.
- The public catalog mixes chat, embeddings, rerankers, and other modalities — the adapter filters to chat-capable models only.
- Model licenses and terms vary; check each model's page on build.nvidia.com.
