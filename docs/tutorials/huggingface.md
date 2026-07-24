# Hugging Face Inference Providers (`huggingface`)

## Free access

Free Hugging Face accounts receive a small **monthly routed-inference credit** (currently ~$0.10/month). Models are credit-covered, not individually zero-priced. Evidence: [Inference Providers pricing](https://huggingface.co/docs/inference-providers/en/pricing).

## 1. Get credentials

- Sign up at [huggingface.co](https://huggingface.co/).
- Create a **read** access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
- Confirm your account still has monthly inference credit in the HF billing/settings area.

## 2. Enable in TOML

```toml
[providers.huggingface]
enabled = true
default_model = "openai/gpt-oss-20b:fastest"

[providers.huggingface.options]
# Opt into auto routing only after confirming remaining credit.
automatic = false
free_credit_confirmed = false
```

Set both `automatic = true` and `free_credit_confirmed = true` after checking credit.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set huggingface --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider huggingface
```

Keys go to `huggingface.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models huggingface --refresh
free-llm --config ./my-free-llm.toml find 'gpt-oss'
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model huggingface:openai/gpt-oss-20b:fastest
```

`auto` includes Hugging Face only when `automatic = true` and `free_credit_confirmed = true`.

## Notes

- **Required option:** `free_credit_confirmed`; optional `automatic = true` for `auto`.
- Credit is very small — suitable for light testing, not sustained use.
- Using a personal provider key (BYOK) may bypass HF credit but bills the upstream provider.
