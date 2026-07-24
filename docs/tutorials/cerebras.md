# Cerebras Inference (`cerebras`)

## Free access

New accounts receive a **one-time $5 credit** after adding a verified payment method; it expires after **30 days**. There is no automatic charge until you purchase more credits. Evidence: [Cerebras rate limits](https://inference-docs.cerebras.ai/support/rate-limits).

## 1. Get credentials

- Sign up at [cloud.cerebras.ai](https://cloud.cerebras.ai/) (or the current Cerebras console).
- Add a verified payment method to activate the welcome credit.
- Confirm trial credit remains and you have not purchased additional credits.
- Create an API key in the vendor console.

## 2. Enable in TOML

```toml
[providers.cerebras]
enabled = true
default_model = "gpt-oss-120b"

[providers.cerebras.options]
trial_credit_remaining_confirmed = false
no_purchased_credits_confirmed = false
```

Set both options to `true` after verifying trial status in the console.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set cerebras --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider cerebras
```

Keys go to `cerebras.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models cerebras --refresh
free-llm --config ./my-free-llm.toml find 'gpt-oss-120b' --include-trials
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model cerebras:gpt-oss-120b --include-trials
```

Trial providers require `--include-trials` on CLI chat/find calls. Never included in `auto`.

## Notes

- **Required options:** `trial_credit_remaining_confirmed`, `no_purchased_credits_confirmed`.
- Marked **non_production** — welcome credit is finite and time-limited.
- **Automatic routing:** `false`; always pass `--include-trials`.
