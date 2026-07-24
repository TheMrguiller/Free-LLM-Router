# Google Gemini Developer API (`gemini`)

## Free access

Google publishes a free tier with per-model RPM/TPM/RPD limits on the Gemini Developer API. The router intersects the live catalog with the official pricing table. Evidence: [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing).

## 1. Get credentials

- Open [Google AI Studio](https://aistudio.google.com/).
- Create a project in a supported region.
- Generate an API key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).
- Confirm the project remains on the **free tier** (not billing-enabled for paid usage).

## 2. Enable in TOML

```toml
[providers.gemini]
enabled = true
default_model = "gemini-2.5-flash-lite"  # or gemini-3.5-flash-lite

[providers.gemini.options]
# Set true only after confirming the project is on the free tier.
free_tier_project_confirmed = false
```

Set `free_tier_project_confirmed = true` after you verify the project in AI Studio.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set gemini --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider gemini
```

Keys go to `gemini.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models gemini --refresh
free-llm --config ./my-free-llm.toml find 'gemini-2.5-flash-lite'
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model gemini:gemini-2.5-flash-lite
free-llm --config ./my-free-llm.toml chat 'Hello' --model auto
```

`auto` includes Gemini only after `free_tier_project_confirmed = true`.

## Notes

- **Required option:** `free_tier_project_confirmed` — the catalog alone does not prove free-tier status.
- Limits apply to the **project**, not each key; RPD resets at Pacific midnight.
- On the free tier, Google may use content to improve products — check Google's data-use policy.
- Pricing evidence expires periodically; stale evidence marks models as `UNKNOWN` until refreshed.
