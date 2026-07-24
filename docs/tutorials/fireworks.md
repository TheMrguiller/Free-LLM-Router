# Fireworks AI (`fireworks`)

## Free access

New accounts receive a **one-time $1 credit**. Without a payment method, usage **stops at exhaustion**; paid credits and auto top-up are outside this free route. Evidence: [Fireworks $1 credit FAQ](https://docs.fireworks.ai/faq-new/billing-pricing/what-happens-when-i-finish-my-1-dollar-credit).

## 1. Get credentials

- Sign up at [app.fireworks.ai](https://app.fireworks.ai/) (or the current Fireworks console).
- Confirm the **$1 starter credit** remains and **no payment method** is attached.
- Create an API key in the vendor console.

## 2. Enable in TOML

```toml
[providers.fireworks]
enabled = true

[providers.fireworks.options]
trial_credit_remaining_confirmed = false
no_payment_method_confirmed = false
```

Set both options to `true` after verifying credit and billing status.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set fireworks --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider fireworks
```

Keys go to `fireworks.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models fireworks --refresh
free-llm --config ./my-free-llm.toml find 'llama' --include-trials
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model fireworks:<model_id> --include-trials
```

Requires `--include-trials`. Pick a serverless model from `models fireworks --refresh`.

## Notes

- **Required options:** `trial_credit_remaining_confirmed`, `no_payment_method_confirmed`.
- Marked **non_production** — credit is finite.
- Discovery filters to serverless-supported models only.
- **Automatic routing:** `false`.
