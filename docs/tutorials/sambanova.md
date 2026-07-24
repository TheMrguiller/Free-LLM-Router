# SambaNova Cloud (`sambanova`)

## Free access

SambaNova's current signup requires a **payment method and purchased credits** before the first API request. The named "Free" tier describes **rate limits**, not zero-priced inference. This provider is **paid** and excluded from free routing. Evidence: [SambaNova plans](https://cloud.sambanova.ai/plans).

## 1. Get credentials

- Sign up at [cloud.sambanova.ai](https://cloud.sambanova.ai/).
- Add a payment method and purchase credits (required for API access).
- Create an API key in the SambaNova vendor console.

## 2. Enable in TOML

```toml
[providers.sambanova]
enabled = true
# No free-tier confirmation flags — this is a paid provider.
```

Only enable if you intend to pay for inference.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set sambanova --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider sambanova
```

Keys go to `sambanova.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models sambanova --refresh
```

Model discovery may return `PAID` status for all entries.

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model sambanova:<model_id> --allow-paid
```

**Always** pass `--allow-paid`. Never included in free `auto` routing.

## Notes

- **`free_kind: none`** — not for free routing.
- No model discovery policy — catalog may show all models as paid.
- For free inference, use providers like OpenRouter or Groq instead.
