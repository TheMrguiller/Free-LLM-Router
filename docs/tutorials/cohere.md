# Cohere Trial API (`cohere`)

## Free access

**Evaluation keys** are free for proof-of-concept use with a limit of **1,000 calls/month** and ~20 RPM per model. They are not production keys. Evidence: [Cohere rate limits](https://docs.cohere.com/v2/docs/rate-limits).

## 1. Get credentials

- Sign up at [dashboard.cohere.com](https://dashboard.cohere.com/) (or the current Cohere console).
- Create an **evaluation / trial** API key (not a production key).
- Confirm the key type in the dashboard.

## 2. Enable in TOML

```toml
[providers.cohere]
enabled = true
default_model = "command-a-plus-05-2026"

[providers.cohere.options]
evaluation_key_confirmed = false
```

Set `evaluation_key_confirmed = true` after confirming you hold an evaluation key.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set cohere --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider cohere
```

Keys go to `cohere.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models cohere --refresh
free-llm --config ./my-free-llm.toml find 'command' --include-trials
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model cohere:command-a-plus-05-2026 --include-trials
```

Requires `--include-trials`. Never included in `auto`.

## Notes

- **Required option:** `evaluation_key_confirmed`.
- Marked **non_production** — 1,000 calls/month cap.
- `/models` shows accessibility, not zero price; status is `TRIAL_ONLY`.
