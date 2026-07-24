# Vercel AI Gateway (`vercel`)

## Free access

Each Vercel team receives **$5/month** in AI Gateway credit while on the free modality. Purchasing AI Gateway credits permanently ends the recurring free credit. Evidence: [AI Gateway pricing](https://vercel.com/docs/ai-gateway/pricing).

## 1. Get credentials

- Sign up at [vercel.com](https://vercel.com/).
- Enable AI Gateway for your team in the Vercel dashboard.
- Create an AI Gateway API key in the vendor console.
- Confirm your team has not switched to paid AI Gateway credits.

## 2. Enable in TOML

```toml
[providers.vercel]
enabled = true
default_model = "google/gemini-2.5-flash-lite"

[providers.vercel.options]
# Opt into auto routing only after confirming remaining free credit.
automatic = false
free_credit_confirmed = false
```

Set both `automatic = true` and `free_credit_confirmed = true` after checking modality and balance.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set vercel --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider vercel
```

Keys go to `vercel.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models vercel --refresh
free-llm --config ./my-free-llm.toml find 'gemini-2.5-flash-lite'
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model vercel:google/gemini-2.5-flash-lite
```

`auto` includes Vercel only when `automatic = true` and `free_credit_confirmed = true`.

## Notes

- **Required option:** `free_credit_confirmed`; optional `automatic = true` for `auto`.
- All catalog models are `CREDIT_COVERED`, not `VERIFIED_FREE`.
- Balance is not always verifiable via API — you must check the Vercel dashboard.
- Route suffixes (`:fastest`, `:cheapest`) change the effective provider and cost.
