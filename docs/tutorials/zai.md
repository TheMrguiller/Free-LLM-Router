# Z.AI Open Platform (`zai`)

## Free access

Z.AI publishes specific `*-flash` models with zero input and output price. The router uses a dated official pricing snapshot because there is no documented inference listing endpoint. Evidence: [Z.AI pricing](https://docs.z.ai/guides/overview/pricing).

## 1. Get credentials

- Sign up at [z.ai](https://z.ai/).
- Create an API key in the Z.AI vendor console (see [account limits](https://z.ai/manage-apikey/rate-limits)).
- Note your effective rate limits in the console.

## 2. Enable in TOML

```toml
[providers.zai]
enabled = true
default_model = "glm-4.7-flash"
```

No confirmation flags are required. Automatic routing is enabled by default.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set zai --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider zai
```

Keys go to `zai.keys` (gitignored).

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models zai --refresh
free-llm --config ./my-free-llm.toml find 'glm-4.7-flash'
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model zai:glm-4.7-flash
free-llm --config ./my-free-llm.toml chat 'Hello' --model auto
```

`auto` includes Z.AI while pricing evidence remains valid.

## Notes

- Verified free models at registry date: `glm-4.7-flash`, `glm-4.5-flash`, `glm-4.6v-flash`.
- No live `/models` discovery — models become `UNKNOWN` when evidence expires.
- A free cache-storage promotion on another model does not make its inference free.
