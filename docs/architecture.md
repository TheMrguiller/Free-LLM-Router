# Implemented architecture (v0.1)

**New here?** Start with the [root README](../README.md) and [provider setup tutorials](tutorials/README.md).

## Goal and principles

The library provides a uniform async API to discover models with free access, distribute load across credentials, and run chat or streaming over heterogeneous providers. It optimizes latency, connections, and quota consumption without hiding differences that can cause charges, privacy loss, or incorrect results.

Non-negotiable principles:

1. **Free with evidence:** no model enters the free router without an explicit source and status.
2. **Async-first:** a single internal async path, without duplicating network logic for the synchronous facade.
3. **One connection, many calls:** persistent HTTP clients, pooling, and bounded concurrency.
4. **Quota before key:** the unit of rotation and cooldown is the real quota group, not always the API key.
5. **No heavy SDK per provider:** thin adapters on top of `httpx`, with normalized types and access to the native response.
6. **Explicit failures:** do not turn errors, unknown balance, or stale catalog into free availability.
7. **Security by default:** redacted secrets, verified TLS, and content telemetry disabled.

It is not a goal to create accounts, bypass anti-abuse limits, resell evaluation plans, or guarantee productive capacity of a free tier.

## Components

```mermaid
flowchart LR
    U["User application"] --> C["AsyncLLMClient / LLMClient"]
    C --> R["Router and policy"]
    R --> D["Catalog + free evidence"]
    R --> K["KeyPool + quota groups"]
    R --> A["ProviderAdapter"]
    A --> T["Shared HTTP transport"]
    D --> P["Versioned official registry"]
    D --> L["Live provider catalog"]
    K --> Q["Observed cooldowns and limits"]
    T --> X["External API or local Ollama"]
```

### Public client

The main surface should be small and predictable:

```python
async with AsyncLLMClient.from_file("providers.toml") as client:
    models = await client.list_free_models(provider="gemini")
    response = await client.chat(
        "auto",
        messages=[{"role": "user", "content": "Hello"}],
    )

    async for chunk in client.stream_chat(...):
        consume(chunk)
```

The synchronous facade keeps a single event loop in its own thread for its entire
lifetime; it does not create a loop per call. In already-async applications,
prefer `AsyncLLMClient` so the thread serving the event loop is not blocked.

### Provider registry

The registry is versioned data, not a cascade of `if` statements inside the router. Each entry describes:

- identifier, display name, base URL, and default priority;
- endpoints and adapter (`openai`, `gemini`, `cloudflare`, `ollama`,
  `modelscope`, `llm7`, or `ibm`);
- discovery method (`zero_pricing`, `static_intersection`,
  `accessible_on_plan`, `credit_catalog`, `trial_catalog`, `static_only`, or
  `none`);
- free tier class, status, default model, and static models when
  needed;
- official source, verification date, and `evidence_expires_at` when
  free access cannot be fully verified live;
- auto-routing policy and opt-in requirements.

The local registry serves to interpret the live API. It does not replace the
remote catalog except for providers without a documented endpoint, such as Z.AI. Every
volatile economic rule that cannot be fully substantiated from the live
response has an explicit expiry date: when `evidence_expires_at` lapses,
status becomes `UNKNOWN` until new official evidence is published.

### Adapters

All adapters implement a minimal internal protocol:

```python
class ProviderAdapter(Protocol):
    async def list_free_models(self, refresh: bool = False) -> tuple[ModelInfo, ...]: ...
    async def chat(self, request: ChatRequest) -> ChatResponse: ...
    def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamChunk]: ...
    def health(self) -> ProviderHealth: ...
```

Adapters and their factory are not part of the public API. Direct inference
is rejected before opening HTTP, because only `AsyncLLMClient` and
`LLMClient` apply the free catalog, `allow_paid`, and the rest of the economic
barriers.

A base OpenAI-compatible adapter covers OpenRouter, Groq, Cerebras, Mistral,
Vercel, Hugging Face, Cohere, NVIDIA, SambaNova, Fireworks, Scaleway, DashScope,
SiliconFlow, AI21, Z.AI, and DeepSeek. Gemini, Cloudflare, Ollama, and IBM have
native adapters; ModelScope specializes fallback and LLM7 specializes the
economic filter of its OpenAI-compatible catalog. The IBM adapter adds
API key exchange for a temporary IAM token without duplicating the common
retry and rotation policy.

Adding a provider does not require modifying the router: add a registry entry,
associate it with one of the built-in adapters, and add contract tests. External
*entry points* remain a future extension; version
0.1 only loads adapters included in the package.

## Normalized types without losing information

`ChatRequest` preserves messages, model, temperature, max tokens,
tools, output format, and an explicit `provider_options` dictionary.
Timeouts belong to the shared transport.

`ChatResponse` and `StreamChunk` normalize:

- finish reason;
- text and input, output, and total tokens when available;
- tool calls in `tool_calls`, as immutable native mappings;
- provider, requested model, effective model/route, and credential fingerprint;
- total latency and attempted routes;
- native response in `raw`.

`raw` is never logged automatically and may contain sensitive content. The effective model is essential for routers such as OpenRouter, Hugging Face, or Vercel, where the final route may differ from the requested alias.

## Reliable free tier discovery

Each `ModelInfo` includes provider, identifier, name, capabilities communicated by the
catalog, and `FreeTierInfo`: status, class, source, evidence URL,
`verified_at`, `expires_at`, and note. Statuses are `VERIFIED_FREE`,
`PLAN_INCLUDED`, `CREDIT_COVERED`, `TRIAL_ONLY`, `PAID`, and `UNKNOWN`.

The strategy depends on the provider:

- **Zero price:** filter the live catalog by zero input and output cost, for example OpenRouter.
- **Static intersection:** cross live models with an official dated list,
  for example Gemini or Cerebras. If no live catalog exists, as with Z.AI, the
  dated snapshot is the only evidence and must expire.
- **Accessible on plan:** the catalog indicates access; when billing may exist,
  a configuration confirmation attests that the user reviewed
  the plan, for example Mistral.
- **Credit-covered catalog:** list candidates, but keep them out
  of `auto` until the user confirms modality and balance, for example Vercel
  and Hugging Face. Without that confirmation the listing returns `UNKNOWN`; v0.1 does
  not query wallets.
- **Trial:** return models only when the user enables trials; never
  mix them with recurring availability. If the provider may bill when
  credit runs out, also require an explicit confirmation of the risk or that no
  payment method exists.
- **No evidence:** `UNKNOWN` or empty list. A probe call that may incur cost is not used for classification.

The cache has four properties:

1. Independent TTL per provider and per evidence type.
2. *Single-flight*: one hundred coroutines requesting the same catalog trigger a single external call.
3. A *stale* remote catalog never authorizes inference. On failure after
   TTL expiry, the free route fails explicitly instead of reusing
   old availability.
4. Manual invalidation via `clear_model_cache()` or `refresh=True`; catalog
   errors do not turn the local snapshot into current evidence.

The user can change base URL, default model, and automatic opt-in,
but cannot turn an `UNKNOWN` status into free from configuration.

Routes whose catalog does not allow testing for absence of charges also require
configuration confirmations before acquiring a credential or sending the
request:

- Gemini: `free_tier_project_confirmed = true`;
- Groq: `free_plan_confirmed = true`;
- Cerebras: `include_trials=True`, `trial_credit_remaining_confirmed = true`, and
  `no_purchased_credits_confirmed = true`;
- Cloudflare: global `account_id` or on each credential profile, and
  `no_paid_overage_confirmed = true`;
- Mistral: `free_mode_confirmed = true`;
- Vercel and Hugging Face, if enabled in `auto`: `automatic = true` and
  `free_credit_confirmed = true`;
- IBM watsonx.ai: global `project_id` or on each credential profile, and
  `lite_plan_confirmed = true`;
- Cohere: `evaluation_key_confirmed = true`;
- NVIDIA: `developer_access_confirmed = true`;
- SiliconFlow: `identity_verified_confirmed = true`;
- DashScope: `include_trials=True` on the call and
  `free_quota_only_confirmed = true` in its options;
- Fireworks: `include_trials=True`, `trial_credit_remaining_confirmed = true`, and
  `no_payment_method_confirmed = true`;
- Scaleway: `include_trials=True`, `allow_paid=True`,
  `free_tier_remaining_confirmed = true`, and
  `paid_overage_risk_confirmed = true`;
- ModelScope: `non_commercial_use_confirmed = true`.

In addition, `provider_options` capable of enabling billable plugins, search, or
fallback models are rejected on free routes; they require
`allow_paid=True`.

These fields are conscious user declarations, not balance telemetry.
A missing confirmation blocks inference, although the model listing
may still be queried for diagnostics.

## Configuration and secret loading

The simple mode contains a list of keys and, optionally, a common group:

```toml
[providers.groq]
enabled = true
api_keys = ["env:GROQ_KEY_PERSONAL_A", "env:GROQ_KEY_PERSONAL_B"]
quota_group = "groq-org-personal"
```

In this mode all keys inherit the provider's `quota_group` and `options`. When keys belong to different accounts or projects, the
file can describe each credential separately:

```toml
[providers.cloudflare]
enabled = true

[providers.cloudflare.options]
no_paid_overage_confirmed = true

[[providers.cloudflare.credentials]]
api_key = "env:CLOUDFLARE_ACCOUNT_A_TOKEN"
quota_group = "cloudflare-account-a"
account_id = "ACCOUNT_A_ID"

[[providers.cloudflare.credentials]]
api_key = "env:CLOUDFLARE_ACCOUNT_B_TOKEN"
quota_group = "cloudflare-account-b"
account_id = "ACCOUNT_B_ID"
```

Each `ProviderCredential` contains the key, its optional `quota_group`, and an immutable
map of options tied to that key. Additional table fields,
such as `account_id` for Cloudflare or `project_id` for IBM, go into that map. `options = { ... }` is also accepted inside the profile. A `quota_group` defined in
`[providers.<name>]` is the default for `api_keys` and any
profile that does not declare its own.

`base_url`, the implicit region in it, headers, default
model, and cache configuration remain provider properties. They cannot vary per credential: all profiles in a block
share the same regional endpoint.

Referencing environment variables or a secret store is recommended instead of writing values. v0.1 does not audit POSIX file permissions, so the user must protect the file. Keys do not appear in `repr`, normalized errors,
health snapshots, or library configuration dumps.

Each credential receives a truncated SHA-256 fingerprint for observability. A recognizable key prefix is neither stored nor displayed. Both the file and
the programmatic API (`ProviderCredential` and `KeySpec`) allow assigning
`quota_group` per key.

## Key selection and rotation

`KeyPool` maintains state per credential and per group:

- enabled, disabled, or in cooldown;
- in-flight requests;
- success, error, authentication, and rate limit counters;
- availability instant computed from cooldown and `Retry-After`.

Default selection is `round_robin`; `least_loaded` distributes concurrency
toward the key with fewer in-flight requests. A **lease** increments the
counter atomically and is settled in `finally`, including on cancellation.

Error handling:

| Signal | Action on credential | Action on group |
|---|---|---|
| 401 / invalid key | Disable until configuration reload | None, unless common evidence |
| 403 for plan or region | Release without disabling: does not prove the key is invalid | None |
| 429 with shared scope | Credential cooldown | Cooldown entire `quota_group` |
| Daily quota exhausted | Keep key in cooldown until reset, with configurable cap | Share cooldown if `quota_group` exists |
| 5xx / timeout | Brief cooldown and bounded retry | None |
| Balance exhausted / 402 | Disable that key | Disable entire `quota_group`, if it exists |

Rotation must not bounce indefinitely between keys in the same group after a 429. If credentials belong to independent legitimate accounts, distinct groups allow continuation; the library does not attempt to deduce or exploit identities to evade terms of service.

## Retries, fallback, and cooldown

The budget is bounded by attempts per provider, total route
attempts, and `httpx` timeouts. `Retry-After` is respected in seconds or HTTP
date; in its absence exponential backoff with jitter is used. Waiting is
cancellable.

| Error | Policy |
|---|---|
| 400, model 404, 422 | Do not repeat the same request; fix parameters or invalidate catalog |
| 401 | Disable the key and try another available one |
| 402 | Disable the key or its entire quota group without treating it as temporary rate limit |
| 403 | Do not retry within the provider; allow `auto` fallback |
| 408, 409, 425 | Limited retry |
| 429 | Respect reset/cooldown and try another independent group |
| 500, 502, 503, 504 and connection failures | With `Retry-After`, cool down and switch provider; without it, bounded backoff |

v0.1 does not synthesize idempotency keys. A streaming response that has already
emitted any event to the user **is not retried or switched to another
provider**, because that would duplicate text or tools. Before the first chunk,
normal policy may apply.

Fallback between providers only occurs if:

- the user uses `model="auto"`;
- the route is enabled, has credentials, and economic confirmations;
- the default model appears as usable without payment in the current
  catalog;
- visible streaming has not started.

Trials, restricted providers, and paid endpoints are not included without their
corresponding opt-ins. No speculative parallel requests are made to
multiple providers: saving a few milliseconds at the cost of duplicating tokens and
quota contradicts the goal.

A provider-scoped `Retry-After` triggers a fast cut before even reading
a streaming error body: concurrent calls move to the next
route without creating a stampede. 401, 402, and 429 still update key or
group from headers before consuming a slow body.

## Streaming and backpressure

The transport supports SSE, line-delimited JSON, and native streams via incremental parsers. Requirements:

- do not accumulate the entire response before delivering chunks;
- propagate backpressure: if the consumer is slow, do not keep reading without limit;
- close the HTTP response on cancellation, timeout, `aclose()`, or client
  close; the synchronous iterator also offers a context manager for early
  exits;
- tolerate arbitrary UTF-8 splits and events across packets;
- ignore keep-alives, validate `[DONE]`, and preserve final usage events;
- normalize text deltas, tool calls, finish reason,
  errors, and usage without inventing fields;
- treat a 2xx stream that ends without text, tool calls, usage, or
  finish reason as failed, allowing rotation before exposing output;
- do not reconnect after the first emitted chunk.

Configurable timeouts separately cover connection, pool, write, read, and total.
v0.1 shares those values between normal chat and streaming.

## Transport and performance

A shared `httpx.AsyncClient` is used per client instance, never one per
request. Configuration includes global limits, keep-alive, TLS, and HTTP/2
with `httpx` fallback to HTTP/1.1.

Performance decisions:

- Python 3.11 or higher and async code without blocking on the hot path;
- global connection limits and `least_loaded` selection to distribute concurrency;
- efficient standard serialization, with optional `orjson` without making it required;
- immutable, precomputed provider metadata;
- catalog and policy caching, not prompt/response caching unless explicitly requested;
- incremental streaming parsing and truncated error messages;
- bounded shutdown via `async with` and an idempotent `aclose()`. Closing
  blocks new requests immediately and waits for resources up to a hard
  deadline; a faulty transport that suppresses `CancelledError` may temporarily
  retain a lease, but does not start new attempts or rotations.

Locks cover only selection/state update; never a network operation or backoff wait. Cancellation releases leases and sockets in `finally`.

## Security and privacy

- TLS remains verified by default; `transport.verify_tls = false` is an
  explicit escape hatch under user responsibility.
- Custom base URLs are validated against `https`; HTTP is allowed on
  loopback or via `options.allow_insecure_http = true`. In server
  applications an additional allowlist is advisable to avoid SSRF and access to internal
  networks.
- Free evidence is tied to the official endpoint. A custom
  `base_url` requires `options.custom_base_url_confirmed = true` before
  receiving credentials, returns models as `UNKNOWN`, and only allows
  inference with `allow_paid=True`. Local Ollama on loopback is the exception.
- Keys are never sent in query strings: they normally travel in headers;
  IBM requires an HTTPS form to the IAM service and the inference endpoint
  receives only the temporary token. Each request forces `follow_redirects=False`,
  even if the user injects a client configured to follow them.
- `trust_env=False` avoids implicit proxies; a proxy is used only from
  explicit configuration.
- Provider errors and observable structures pass through a redactor of
  sensitive fields and configured secrets. The library does not implement
  automatic logging or telemetry.
- The interface exposes relevant policies: Gemini Free data usage, ModelScope non-commercial restriction, Cohere/NVIDIA evaluation conditions, and absence of SLA.
- Tools and structured JSON are validated before executing actions in the application; the library only returns the proposed call.

The library enables resilient rotation, not quota evasion. It must include a visible warning that multiple accounts may be prohibited by terms or anti-abuse controls and that the user is responsible for authorization.

## Observability

v0.1 exposes `health()` with configured, available, cooldown,
disabled, and in-flight keys. Responses add irreversible
credential fingerprint, provider, model, latency, usage, and attempts. An external integration
can build metrics such as:

- provider, requested and effective model;
- irreversible credential fingerprint and logical `quota_group`;
- attempts, fallback, and cooldown reason;
- total latency, TTFT, and stream duration;
- 429, errors by class, and time until reset;
- tokens, neurons, or other usage reported by the response;
- age and source of free evidence.

Prompts, responses, API keys, and authorization headers must stay out of
metrics and traces created by the user application.

## Extensibility and compatibility

Unknown provider fields are preserved in `raw`. v0.1 routes by
priority and free evidence; advanced filtering by capability, context, and
data policy is outside this first scope.

To add a provider:

1. Add a versioned entry with official sources and free policy.
2. Implement the protocol or configure the OpenAI-compatible adapter.
3. Add sanitized fixtures and contract tests with `httpx.MockTransport`.
4. Test catalog, free classification, chat, streaming, errors, cancellation, and redaction.
5. Define quota scope, auto-routing, legal requirements, and TTL.
6. Run a real integration only under an opt-in variable; never in the normal suite.

v0.1 only loads built-in adapters; a provider
plugin system does not exist yet.

## Testing strategy

The suite is deterministic and does not consume free tier:

- **Unit:** normalization, pricing policies, key selection, TTL, backoff, SSE/NDJSON parsing, and redaction.
- **Per-adapter contract:** exact requests, authentication, models, chat, errors, and streaming via fake transport.
- **Concurrency:** single-flight, leases, cancellation, and group cooldown without races.
- **Security:** no key reappears in representations; `UNKNOWN` does not
  authorize inference and confirmations are validated before acquiring a
  key.

Covered cases include `Retry-After`, 401/402/429, cancellation,
interrupted streaming, single-flight, cache without *stale* authorization, expired
evidence, and concurrent rotation.

## Selection order

`auto` uses the versioned registry priority and discards routes without credentials,
confirmations, or current free evidence. Within each provider,
`round_robin` or `least_loaded` chooses the healthy key. `TRIAL_ONLY` and paid
routes require specific opt-in; v0.1 does not reorder providers based on historical
latency or balance.
