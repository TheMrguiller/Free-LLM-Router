# Scaleway Generative APIs (`scaleway`)

## Free access

Each new customer receives a **one-time 1,000,000-token** Serverless free tier. From token **1,000,001**, usage is **billed automatically** with no hard cut-off. Evidence: [Scaleway Generative APIs FAQ](https://www.scaleway.com/en/docs/generative-apis/faq/).

## 1. Get credentials

- Create a Scaleway account at [scaleway.com](https://www.scaleway.com/).
- Enable **Generative APIs** in the [Scaleway console](https://console.scaleway.com/).
- Create a **secret key** for API access.
- Monitor token usage — billing starts immediately after the free million tokens.

## 2. Enable in TOML

```toml
[providers.scaleway]
enabled = true

[providers.scaleway.options]
free_tier_remaining_confirmed = false
paid_overage_risk_confirmed = false
```

Set both options to `true` only after confirming remaining free tokens **and** accepting overage billing risk.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set scaleway --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider scaleway
```

Keys go to `scaleway.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models scaleway --refresh
free-llm --config ./my-free-llm.toml find 'qwen' --include-trials
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model scaleway:<model_id> --include-trials --allow-paid
```

Requires **both** `--include-trials` and `--allow-paid`. Never included in `auto`.

## Notes

- **Required options:** `free_tier_remaining_confirmed`, `paid_overage_risk_confirmed`.
- **`requires_allow_paid`** — the router will block calls without `allow_paid=true` because overage is automatic.
- Marked **non_production** — set spend alerts in the Scaleway console.
- **Automatic routing:** `false`.
