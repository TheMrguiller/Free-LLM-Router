# GroqCloud (`groq`)

## Free access

Groq publishes per-model rate limits for accounts on the Free plan. Accessible models are intersected with the official Free table. Evidence: [Groq rate limits](https://console.groq.com/docs/rate-limits).

## 1. Get credentials

- Sign up at [console.groq.com](https://console.groq.com/).
- Confirm your organization is on the **Free** plan (no billing enabled).
- Create an API key at [console.groq.com/keys](https://console.groq.com/keys).

## 2. Enable in TOML

```toml
[providers.groq]
enabled = true
default_model = "llama-3.1-8b-instant"

[providers.groq.options]
# Set true only after confirming the org is still on the Free plan.
free_plan_confirmed = false
```

Set `free_plan_confirmed = true` after checking the plan in the Groq console.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set groq --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider groq
```

Keys go to `groq.keys` (gitignored). You can add multiple keys; they share the same organization quota.

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models groq --refresh
free-llm --config ./my-free-llm.toml find 'llama-3.1-8b-instant'
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model groq:llama-3.1-8b-instant
free-llm --config ./my-free-llm.toml chat 'Hello' --model auto
```

`auto` includes Groq only after `free_plan_confirmed = true`.

## Notes

- **Required option:** `free_plan_confirmed`.
- Rate limits (RPM, RPD, TPM, TPD) are **organization-scoped**; all keys share the ceiling.
- A custom `base_url` does not inherit free evidence and may require `allow_paid`.
