# Cloudflare Workers AI (`cloudflare`)

## Free access

Workers Free and Paid plans both include **10,000 neurons per day** per account (resets 00:00 UTC). On Free, usage stops when exhausted; on Paid, overage is billed. Evidence: [Workers AI pricing](https://developers.cloudflare.com/workers-ai/platform/pricing/).

## 1. Get credentials

- Log in to the [Cloudflare dashboard](https://dash.cloudflare.com/).
- Note your **Account ID** (Overview page for any account).
- Create an API token with **Workers AI** read/write permissions (or use a Global API Key — tokens are preferred).
- Confirm you are on **Workers Free** if you want to avoid overage billing.

## 2. Enable in TOML

```toml
[providers.cloudflare]
enabled = true
default_model = "@cf/meta/llama-3.1-8b-instruct-fp8-fast"

[providers.cloudflare.options]
# Set true only after confirming the plan will not bill overage.
no_paid_overage_confirmed = false

[[providers.cloudflare.credentials]]
api_key = "env:CLOUDFLARE_AI_TOKEN"
quota_group = "cloudflare-main"
account_id = "YOUR_ACCOUNT_ID"
```

Set `no_paid_overage_confirmed = true` on Workers Free (or after accepting no-overage policy). `account_id` is required per credential profile.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set cloudflare --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider cloudflare
```

Keys go to `cloudflare.keys` (gitignored). `account_id` stays in the TOML (not a secret).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models cloudflare --refresh
free-llm --config ./my-free-llm.toml find 'llama-3.1-8b'
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model 'cloudflare:@cf/meta/llama-3.1-8b-instruct-fp8-fast'
```

Excluded from `auto` by default. All models share the same daily neuron pool.

## Notes

- **Required options:** `account_id` (in credentials) and `no_paid_overage_confirmed`.
- Models are not individually free — neuron cost varies by model and token count.
- Multiple tokens for the same account should share a `quota_group`.
