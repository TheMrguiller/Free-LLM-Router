# Mistral Studio API (`mistral`)

## Free access

Mistral's **Free mode** lets you create API keys for evaluation and prototyping with the lowest rate limits. Models are plan-included, not individually zero-priced. Evidence: [Mistral rate limits and Free mode](https://help.mistral.ai/en/articles/698531-why-am-i-hitting-api-rate-limits-and-how-do-i-increase-them).

## 1. Get credentials

- Sign up at [console.mistral.ai](https://console.mistral.ai/) (or the current Mistral admin console).
- Confirm your organization is in **Free mode** under billing/subscriptions.
- Create an API key in the Mistral vendor console.

## 2. Enable in TOML

```toml
[providers.mistral]
enabled = true
default_model = "mistral-small-latest"

[providers.mistral.options]
# Set true only after confirming the org is still in Free mode.
free_mode_confirmed = false
```

Set `free_mode_confirmed = true` after verifying Free mode in the console.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set mistral --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider mistral
```

Keys go to `mistral.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models mistral --refresh
free-llm --config ./my-free-llm.toml find 'mistral-small'
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model mistral:mistral-small-latest
```

Excluded from `auto` by default. Specify the provider explicitly after confirming Free mode.

## Notes

- **Required option:** `free_mode_confirmed`.
- **Automatic routing:** `false` — not in `auto` until you manually route to it.
- `/models` shows accessibility, not zero price; status is `PLAN_INCLUDED`.
- Limits combine RPS, tokens/minute, and tokens/month — check *Usage and Limits* in the console.
