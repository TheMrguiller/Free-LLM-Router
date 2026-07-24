# Inference providers with free access

**Setup tutorials:** [docs/tutorials/README.md](tutorials/README.md) — short per-provider guides for `free-llm setup`.

Last official source verification: **July 23, 2026**.

This document separates models that are truly free from plans, credits, and trials that only temporarily cover their cost. Conditions change frequently; the catalog delivered by the library must combine live information with dated official rules, never relying solely on this table.

## What "free tier" means

`free` must not be modeled as a boolean. At minimum, each `list_free_models()` result must carry one of these statuses, the source that justifies it, and the verification date:

| Status | Meaning |
|---|---|
| `VERIFIED_FREE` | The provider publishes zero price for that specific model and modality. |
| `PLAN_INCLUDED` | The model consumes a recurring quota included in a free plan; it does not necessarily have zero price. |
| `CREDIT_COVERED` | Usage is billed, but covered by periodic credit while balance remains. |
| `TRIAL_ONLY` | Only an initial, finite, non-recurring credit or permission exists. |
| `PAID` | The API requires balance or billing. |
| `UNKNOWN` | Insufficient evidence to assert that usage will be free. |

Status depends on several dimensions: model, modality (chat, vision, batch, cache), region, account/project, plan, date, and endpoint. The same model may be free on OpenRouter and paid on the vendor's direct API, or have free input but paid output. The library must be conservative: `UNKNOWN` never automatically enters a free route.

Recommended detection:

1. Obtain the accessible catalog from the provider's official API.
2. Normalize identifiers and capabilities without erasing the native identifier.
3. Cross it with prices, plan, or an official dated list.
4. When available, query the account's real balance or quota.
5. Return evidence (`source`, `verified_at`, `expires_at`, and applied policy) alongside the model.
6. Cache the result with a short TTL, but do not use a `stale` catalog to
   authorize inference. Every economic rule that cannot be fully verified
   live carries `evidence_expires_at` and becomes `UNKNOWN` when
   it expires.

## Decision matrix

| Class | Provider | Inference / chat | Model discovery | How free access is substantiated | Automatic routing |
|---|---|---|---|---|---|
| Recurring core | OpenRouter | `POST https://openrouter.ai/api/v1/chat/completions` | `GET https://openrouter.ai/api/v1/models` | `:free` suffix and input/output price equal to zero | Yes |
| Recurring core | LLM7.io | `POST https://api.llm7.io/v1/chat/completions` | `GET https://api.llm7.io/v1/models` | Chat only `tier=turbo` and `usage_based_only=false`; never `pro` | Yes, after confirming Free token |
| Recurring core | Google Gemini | `POST .../v1beta/models/{model}:generateContent`; also OpenAI compatibility | `GET .../v1beta/models` | Intersection of live catalog with official free tier pricing table | Yes, after confirming Free project |
| Recurring core | Groq | `POST https://api.groq.com/openai/v1/chat/completions` | `GET .../openai/v1/models` | Models accessible under per-model Free plan limits published officially | Yes, after confirming Free plan |
| Trial | Cerebras | `POST https://api.cerebras.ai/v1/chat/completions` | `GET /v1/models`; public metadata at `GET /public/v1/models` | 5 USD after verifying payment method, valid for 30 days | No; requires opt-in and remaining credit |
| Recurring core | Mistral | `POST https://api.mistral.ai/v1/chat/completions` | `GET https://api.mistral.ai/v1/models` | Account accessibility in `Free mode`; not zero price per model | Not by default; requires confirming `Free mode` |
| Recurring core | Cloudflare Workers AI | `POST .../accounts/{account_id}/ai/run/{model}` | `GET .../accounts/{account_id}/ai/models/search` | Daily neuron quota shared across all models | Not by default; Paid plan allows overage billing |
| Recurring core | Vercel AI Gateway | `POST https://ai-gateway.vercel.sh/v1/chat/completions` | `GET https://ai-gateway.vercel.sh/v1/models` | Team monthly credit while the account remains on the free modality | Not by default; balance not verifiable |
| Recurring core | Hugging Face Inference Providers | `POST https://router.huggingface.co/v1/chat/completions` | `GET https://router.huggingface.co/v1/models` | Account monthly credit, not free models | Not by default; balance not verifiable |
| Recurring core | Ollama | Cloud: `POST https://ollama.com/api/chat`; local: `POST http://localhost:11434/api/chat` | `GET /api/tags` + `POST /api/show` per model | Cloud Free plan or local execution paid by the user | Local only; Cloud requires confirmation |
| Recurring core | Z.AI | `POST https://api.z.ai/api/paas/v4/chat/completions` | No documented inference listing; dated official registry | Official zero price for specific `*-flash` models | Yes, only while evidence remains valid |
| Recurring core | ModelScope | `POST https://api-inference.modelscope.cn/v1/chat/completions` | Web/OpenAPI catalog filtered by API-Inference support | Daily quota for verified users, non-commercial/non-productive use only | Only with explicit acceptance |
| Recurring core | SiliconFlow | `POST https://api.siliconflow.cn/v1/chat/completions` | `GET /v1/models` intersected with official snapshot | Specific models with zero cost and fixed limits after identity verification | Not by default; requires confirmation |
| Recurring core | IBM watsonx.ai Runtime Lite | `POST {base_regional}/ml/v1/text/chat` | `GET {base_regional}/ml/v1/foundation_model_specs` | 300,000 input+output tokens per month on Lite plan | No; requires confirming plan and project |
| Restricted | Cohere | `POST https://api.cohere.com/v2/chat` | `GET https://api.cohere.com/v1/models` | Evaluation key, not production plan | No; opt-in |
| Restricted | NVIDIA NIM hosted API | `POST https://integrate.api.nvidia.com/v1/chat/completions` | `GET https://integrate.api.nvidia.com/v1/models` | Finite developer credits and per-model conditions/licenses | No; opt-in |
| Paid | SambaNova Cloud | `POST https://api.sambanova.ai/v1/chat/completions` | `GET https://api.sambanova.ai/v1/models` | Current signup requires payment method and credit purchase | Excluded |
| Trial | Alibaba Model Studio / DashScope | `POST {base_regional}/compatible-mode/v1/chat/completions` | Official table and regional console; no general documented OpenAI catalog | Promotional quota per model and region with expiry | No; requires opt-in and `Free Quota Only` |
| Trial | Fireworks AI | `POST https://api.fireworks.ai/inference/v1/chat/completions` | Management API with `supports_serverless=true` | Initial 1 USD credit; suspended when exhausted without payment method | No; requires opt-in and absence of payment method |
| Trial | Scaleway Generative APIs | `POST https://api.scaleway.ai/v1/chat/completions` | `GET https://api.scaleway.ai/v1/models` | First million tokens per customer; then automatic billing | No; requires opt-in and risk acceptance |
| Trial | AI21 Studio | `POST https://api.ai21.com/studio/v1/chat/completions` | Official snapshot of `jamba-large` and `jamba-mini` | Initial 10 USD credit for three months; hard stop without billing | No; requires opt-in and absence of billing data |
| Trial | Replicate | `POST https://api.replicate.com/v1/models/{owner}/{name}/predictions` | `GET /v1/models` and `GET /v1/search` | Some models allow a few initial runs; no uniform guarantee | No |
| Billing risk | Nebius Token Factory | `POST https://api.tokenfactory.nebius.com/v1/chat/completions` | `GET https://api.tokenfactory.nebius.com/v1/models` | Initial 1 USD credit, with card and possible automatic charge | Excluded |
| Unverified credit | Pollinations | `POST https://gen.pollinations.ai/v1/chat/completions` | `GET /v1/models`; detail at `GET /text/models` | Each call consumes Pollen; Quest rewards are not a contractual quota | Excluded |
| Paid | DeepSeek API | `POST https://api.deepseek.com/chat/completions` | `GET https://api.deepseek.com/models` | Direct API bills tokens; free web does not imply free API | Excluded |
| Paid | Together AI | `POST https://api.together.xyz/v1/chat/completions` | `GET https://api.together.xyz/v1/models` | No free trial since 2026; requires balance | Excluded |
| Retired | GitHub Models | Historical endpoint `POST https://models.github.ai/inference/chat/completions` | Historical endpoint `GET https://models.github.ai/catalog/models` | Service fully retired on 2026-07-30 | Excluded |

`{base_regional}` and ellipses represent a URL part that depends on region, account, or model; details are in the following sections.

The executable registry for version 0.1 contains 22 providers: the 13 in the
core, the two restricted, five welcome trials (AI21, Cerebras,
DashScope, Fireworks, and Scaleway), and two paid exclusions (SambaNova and DeepSeek). Replicate is
documented but not integrated because its predictions API does not offer a uniform chat
free tier; Nebius and Pollinations are documented but not integrated due to
unverifiable economic risk; Together is excluded for being paid and
GitHub Models for imminent retirement.

## Core: recurring quota or zero-price models

### OpenRouter

- **Catalog:** `GET /api/v1/models` returns identifier, context, capabilities, and prices. An identifier ending in `:free` is a free variant; also check `pricing.prompt == 0` and `pricing.completion == 0`. `openrouter/free` is a dynamic router, not a stable model.
- **Quota:** free accounts normally have 50 free requests per day; an account that has purchased at least 10 USD in credits may have 1,000 per day. Additional limits and variable availability apply. Not a production guarantee.
- **Discovery:** `list_free_models()` filters the live catalog by variant and zero price. It must preserve the base model, variant, and limits communicated by the API.
- **Keys:** switching keys on the same account does not add quota. Quota grouping must be by account, not by API key string.

Official sources: [free variants](https://openrouter.ai/docs/guides/routing/model-variants/free), [models](https://openrouter.ai/docs/guides/overview/models), [FAQ and limits](https://openrouter.ai/docs/faq), [quickstart](https://openrouter.ai/docs/quickstart).

### LLM7.io

- **API:** OpenAI-compatible at `https://api.llm7.io/v1`, with chat at
  `/chat/completions` and public catalog at `/models`.
- **Quota:** the Free token has 2 requests/second, 40/minute,
  100/hour, and one million input plus output tokens per 24 hours. These are
  service limits subject to availability, not an SLA.
- **Discovery:** the catalog distinguishes `model_type`, `tier`, and
  `usage_based_only`. The library only accepts chat entries that declare
  simultaneously `tier="turbo"` and `usage_based_only=false`; any missing field,
  multimedia model, or `pro` tier is excluded. It also returns the documented
  `default` selector, never `pro`.
- **Security:** inference requires `options.free_token_confirmed = true`.
  The adapter is marked experimental because the catalog and specific models
  change frequently.

Official sources: [limits](https://docs.llm7.io/limits), [available models](https://docs.llm7.io/guides/models), [quickstart](https://docs.llm7.io/quickstart).

### Google Gemini API

- **Native inference:** `POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent`. The OpenAI-compatible layer uses `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`.
- **Catalog:** `GET https://generativelanguage.googleapis.com/v1beta/models` reports capabilities, but does not contain a reliable free-price indicator.
- **Discovery:** the live catalog is crossed with the official pricing table and free pricing is required for both input and output of the requested modality. Embedded lists carry `verified_at` and `evidence_expires_at` because preview and experimental models change quickly.
- **Quota:** RPM, TPM, and RPD vary by model and tier. They apply to the **project**, not each key; RPD resets at Pacific midnight. AI Studio shows the project's effective limits.
- **Requirements and privacy:** a project and supported region are required. On the free tier, Google may use content to improve its products; the application must show this data-treatment difference.
- **Security:** before inference, configuration requires
  `options.free_tier_project_confirmed = true`; the model catalog alone
  does not prove the project remains on the free tier.

Official sources: [pricing](https://ai.google.dev/gemini-api/docs/pricing), [limits](https://ai.google.dev/gemini-api/docs/rate-limits), [models API](https://ai.google.dev/api/models), [GenerateContent](https://ai.google.dev/api/generate-content).

### GroqCloud

- **API:** OpenAI-compatible under `https://api.groq.com/openai/v1`; offers `/chat/completions` and `/models`.
- **Discovery:** the authenticated catalog is crossed with the current Free table. Do not assume everything in `/models` keeps the same quota or is enabled for the account.
- **Quota:** the official table publishes RPM, RPD, TPM, and TPD per model. Limits are organizational; a project may impose a lower cap but cannot raise the organization's. `retry-after` and `x-ratelimit-*` headers are the operational source.
- **Keys:** all keys in the same organization share the ceiling. A 429 response must cool down the entire quota group when that relationship is known.
- **Security:** inference requires `options.free_plan_confirmed = true` to
  avoid treating an organization with billing enabled as Free.

Official sources: [API reference](https://console.groq.com/docs/api-reference), [limits](https://console.groq.com/docs/rate-limits), [models](https://console.groq.com/docs/models).

### Mistral AI

- **API:** `/v1/chat/completions` and `/v1/models` under `https://api.mistral.ai`.
- **Plan:** `Free mode` allows creating keys and evaluating the API with the lowest limits. It is designed for discovery and prototyping, not sustained production load.
- **Discovery:** `/models` indicates which models the account can use, but does not certify zero price. Returns `PLAN_INCLUDED` when the account is in Free mode and the model is accessible; if the plan cannot be verified, `UNKNOWN`.
- **Quota:** combines RPS, tokens per minute, and tokens per month, with values visible in *Usage and Limits*. Limits are organizational, span workspaces, and may be model-specific; Mistral does not publish a stable universal figure.
- **Security:** excluded from `auto` by default. Inference requires the user to have checked the plan and set
  `options.free_mode_confirmed = true`.

Official sources: [subscriptions and Free mode](https://docs.mistral.ai/admin/billing-usage/subscriptions), [limits](https://help.mistral.ai/en/articles/698531-why-am-i-hitting-api-rate-limits-and-how-do-i-increase-them), [API](https://docs.mistral.ai/api).

### Cloudflare Workers AI

- **Native API:** `POST https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}`. Requires `account_id` and a token with appropriate Workers AI permissions.
- **Catalog:** `GET https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/models/search` allows filtering and obtaining catalog capabilities.
- **Quota:** both Workers Free and Paid include 10,000 neurons per day, reset at 00:00 UTC. On Free, the service stops accepting usage when exhausted; on Paid, overage is billed.
- **Discovery:** models are not individually free. All accessible models consume the same pool, with neuron cost varying by model and tokens. The correct status is therefore `PLAN_INCLUDED` and the router must estimate consumption, not filter by price alone.
- **Security:** excluded from `auto` by default because Workers Paid bills
  overage. All inference requires `account_id`, either in global provider
  options or in each credential profile, and
  `options.no_paid_overage_confirmed = true`.

Official sources: [pricing and neurons](https://developers.cloudflare.com/workers-ai/platform/pricing/), [models API](https://developers.cloudflare.com/api/resources/ai/subresources/models/).

### Vercel AI Gateway

- **API:** OpenAI-compatible at `https://ai-gateway.vercel.sh/v1`; `GET /models` can be queried without authentication and publishes capabilities and prices.
- **Credit:** each Vercel team receives 5 USD monthly for AI Gateway. The period starts with the first request.
- **Important condition:** when purchasing AI Gateway credits, the account switches to paid modality and stops receiving the monthly free credit. BYOK usage may avoid Vercel's margin, but remains subject to the key provider's cost and conditions.
- **Discovery:** all catalog models are `CREDIT_COVERED` candidates, not `VERIFIED_FREE`. Requires combining catalog, team modality, and balance; if balance cannot be known, report as potential coverage, not guaranteed.
- **Security:** excluded from `auto`. Opt-in jointly requires
  `options.automatic = true` and `options.free_credit_confirmed = true`, after
  checking modality and balance.

Official sources: [pricing](https://vercel.com/docs/ai-gateway/pricing), [AI Gateway](https://vercel.com/docs/ai-gateway), [models and providers](https://vercel.com/docs/ai-gateway/models-and-providers).

### Hugging Face Inference Providers

- **API:** OpenAI-compatible router at `https://router.huggingface.co/v1`; `GET /models` exposes models, providers, context, and prices, and `POST /chat/completions` performs chat.
- **Credit:** a Free account currently receives 0.10 USD per month. PRO and organizations have different amounts. It is a very small recurring pool, not a zero-price model list.
- **Discovery:** routable models are marked `CREDIT_COVERED` only when the call is billed through Hugging Face and credit remains. With a personal provider key, Hugging Face credit is not consumed.
- **Routes:** suffixes such as `:fastest`, `:cheapest`, and `:preferred` change provider/route; evidence must reflect the effective route, not only the logical model.
- **Security:** excluded from `auto`. Opt-in jointly requires
  `options.automatic = true` and `options.free_credit_confirmed = true`, after
  checking available credit.

Official sources: [pricing and credits](https://huggingface.co/docs/inference-providers/en/pricing), [Inference Providers](https://huggingface.co/docs/inference-providers/en/index), [Hub API](https://huggingface.co/docs/inference-providers/en/hub-api).

### Ollama local and cloud

- **Local:** base `http://localhost:11434`, no key. `POST /api/chat` infers,
  `GET /api/tags` lists installed models, and `POST /api/show` declares capabilities; OpenAI
  compatibility offers `/v1/chat/completions` and `/v1/models`. There is no
  provider quota: the limit is the user's hardware, memory, power, and concurrency.
- **Cloud:** direct base `https://ollama.com`, authenticated with API key.
  `POST /api/chat`, `GET /api/tags`, and `POST /api/show` keep the Ollama format.
- **Discovery:** each `/api/tags` entry is checked with `/api/show`; it is only
  published if it includes the `completion` capability. This way embedding-only models
  are not advertised as chat routes.
- **Free plan:** includes cloud models and one concurrent run. Consumption is measured by GPU time/utilization; session limits reset every five hours and weekly limits every seven days. Ollama does not publish a fixed token equivalence.
- **Discovery:** separate `LOCAL` from `PLAN_INCLUDED`. A locally installed model does not prove the same cloud model is included, or vice versa.
- **Security:** local on loopback may enter `auto`. Cloud is excluded by
  default and requires `options.no_extra_usage_confirmed = true`, since Pro/Max
  may automatically deduct overage from additional balance.

Official sources: [plans](https://ollama.com/pricing), [Ollama Cloud](https://docs.ollama.com/cloud), [authentication](https://docs.ollama.com/api/authentication), [API](https://docs.ollama.com/api/introduction).

### Z.AI

- **API:** OpenAI-compatible at `https://api.z.ai/api/paas/v4`, with chat at `/chat/completions`.
- **Verified free models:** the official table marked `glm-4.7-flash`, `glm-4.5-flash`, and the vision model `glm-4.6v-flash` with free input and output at the verification date. A free cache storage promotion on another model does not make its inference free.
- **Discovery:** there is no documented inference listing endpoint.
  The adapter uses a versioned official snapshot with `verified_at` and
  `evidence_expires_at`; it cannot detect changes dynamically. When evidence expires,
  models become `UNKNOWN` until the source is reviewed and a
  new registry is published. It never invents `/models` as an authoritative source.
- **Quota:** effective limits are shown in the Z.AI account and may change by model; there is no stable universal public figure.

Official sources: [pricing](https://docs.z.ai/guides/overview/pricing), [models](https://docs.z.ai/guides/overview/overview), [chat](https://docs.z.ai/api-reference/llm/chat-completion), [account limits](https://z.ai/manage-apikey/rate-limits).

### ModelScope API-Inference

- **API:** OpenAI-compatible chat at `https://api-inference.modelscope.cn/v1/chat/completions`.
- **Quota:** 2,000 total calls per day per user and, normally, up to 200 per model per day; some large models drop to 100. Values are dynamic and response headers govern.
- **Requirements:** registered account, Alibaba Cloud linkage, and identity verification. Free service is declared for non-commercial/non-profit use, without SLA or high concurrency; therefore it requires opt-in even though it is in the supported provider core.
- **Security:** inference requires
  `options.non_commercial_use_confirmed = true`; without that acceptance the catalog
  is shown as `UNKNOWN`.
- **Discovery:** the web catalog must be filtered by `API-Inference` support. The repository OpenAPI (`https://modelscope.cn/openapi/v1/models`) alone includes models that may not be inferable. A hypothetical undocumented `/v1/models` only serves as auxiliary signal, never as proof of free access.
- **Executable registry:** version 0.1 uses a dated snapshot of the eligible catalog.
  When `evidence_expires_at` lapses, it returns `UNKNOWN` until evidence is updated;
  it does not treat the snapshot as a live catalog.

Official sources: [limits](https://www.modelscope.cn/docs/model-service/API-Inference/limits), [introduction](https://www.modelscope.cn/docs/model-service/API-Inference/intro), [OpenAPI](https://modelscope.cn/docs/openapi), [filterable catalog](https://modelscope.cn/models?filter=inference_type&tabKey=task).

### SiliconFlow

- **API:** OpenAI-compatible at `https://api.siliconflow.cn/v1`, with
  `/chat/completions` and an authenticated `/models` catalog filterable by type and
  subtype.
- **Free access:** documentation distinguishes free models with zero cost and
  fixed limits from paid models. Some families offer a paid variant with a `Pro/`
  prefix, but absence of that prefix alone does not prove a model is free.
- **Discovery:** `/models` does not expose price. The library intersects live IDs
  with a short official snapshot; initially only includes
  `Qwen/Qwen2.5-7B-Instruct`, explicitly cited by the documentation. The
  snapshot expires and becomes `UNKNOWN` if not re-verified.
- **Requirements:** limits apply per account, not per API key, and access
  to all free models requires identity verification. Inference
  requires `options.identity_verified_confirmed = true` and is excluded from
  `auto` by default.

Official sources: [limits and free models](https://docs.siliconflow.cn/en/userguide/rate-limits/rate-limit-and-upgradation), [model list](https://docs.siliconflow.cn/en/api-reference/models/get-model-list), [introduction and free example](https://docs.siliconflow.cn/en/userguide/introduction).

### IBM watsonx.ai Runtime Lite

- **Quota:** the Lite plan currently includes 300,000 tokens or data points
  per month. For foundation models, input and output are summed. The Lite
  service may be deleted after 30 days of inactivity and must not be treated as a production
  SLA.
- **Authentication:** an IBM Cloud API key is not sent to the inference
  endpoint. It is exchanged via
  `POST https://iam.cloud.ibm.com/identity/token` for a temporary Bearer, which the
  library caches until shortly before expiry.
- **API:** catalog is
  `GET {base_regional}/ml/v1/foundation_model_specs?version=...`; chat and its
  SSE variant are `POST .../ml/v1/text/chat` and
  `POST .../ml/v1/text/chat_stream`. The body uses `model_id`, `project_id`, and
  `messages`.
- **Security:** excluded from `auto`. Inference requires
  `project_id`, either in global provider options or in each credential
  profile, and `options.lite_plan_confirmed = true`, because the regional
  catalog proves model accessibility, not the project's economic plan.

Official sources: [watsonx.ai Runtime plan](https://cloud.ibm.com/catalog/services/watsonxai-runtime), [watsonx.ai API](https://cloud.ibm.com/apidocs/watsonx-ai), [IAM tokens](https://cloud.ibm.com/docs/iam?topic=iam-iamtoken_from_apikey).

## Restricted access: opt-in only

### Cohere Evaluation Keys

- Native chat at `POST https://api.cohere.com/v2/chat`; catalog at `GET https://api.cohere.com/v1/models`.
- *Trial/evaluation keys* are free for evaluation and proof of concept, not production. The published limit is 1,000 calls per month and, for Chat, 20 RPM per model.
- `/models` indicates accessibility and capabilities, not that the model is free. Status is `TRIAL_ONLY` or an equivalent restricted category, and the router must never activate it without consent.
- Inference requires `options.evaluation_key_confirmed = true`.

Official sources: [limits](https://docs.cohere.com/v2/docs/rate-limits), [Chat v2](https://docs.cohere.com/v2/reference/chat), [model list](https://docs.cohere.com/v2/reference/list-models).

### NVIDIA NIM hosted API

- Hosted OpenAI-compatible endpoints use `https://integrate.api.nvidia.com/v1`, with `/chat/completions` and `/models`.
- The public catalog mixes chat, embeddings, rerankers, audio, parsing, and
  detectors. Because its minimal response does not always declare the compatible
  endpoint, the adapter rejects non-chat metadata and unknown families;
  this conservative detection is one reason NVIDIA remains
  marked experimental.
- Developer access may include finite inference credits. Amount, expiry, RPM, and enabled models are shown in account/catalog and change; the model listing does not substantiate remaining free balance.
- Licenses and terms vary by model. Integration is marked restricted and only activated explicitly for prototyping or evaluation.
- Inference requires `options.developer_access_confirmed = true`.

Official sources: [NVIDIA API Catalog](https://build.nvidia.com/), [NIM reference for LLM](https://docs.nvidia.com/nim/large-language-models/latest/api-reference.html), [NVIDIA NIM](https://developer.nvidia.com/nim).

## Trials, promotions, and excluded APIs

### Cerebras Inference

- **API:** OpenAI-compatible at `https://api.cerebras.ai/v1`. Authenticated listing is `GET /v1/models`; `GET https://api.cerebras.ai/public/v1/models` adds public metadata.
- **Current trial:** new accounts receive 5 USD after adding a verified payment
  method. Credit expires after 30 days and covers all public models. Without a payment method, Playground and API remain inactive.
- **Discovery:** live catalog plus Free Trial table. Models are retired
  quickly, so an isolated static list is invalid. The current snapshot only covers `gpt-oss-120b` and `zai-glm-4.7`.
- **Operation:** respect quota headers and temporary reduction notices; do not select a model that no longer appears in the catalog even if it remains in the local registry.
- **Security:** excluded from `auto` and requires `include_trials=True`,
  `options.trial_credit_remaining_confirmed = true`, and
  `options.no_purchased_credits_confirmed = true`. Cerebras states it does not
  charge until the user purchases additional credit; after a purchase this
  route is no longer considered a trial.

Official sources: [limits](https://inference-docs.cerebras.ai/support/rate-limits), [pricing](https://inference-docs.cerebras.ai/support/pricing), [model list](https://inference-docs.cerebras.ai/api-reference/models/list-models), [public catalog](https://inference-docs.cerebras.ai/api-reference/models/public-models), [chat](https://inference-docs.cerebras.ai/api-reference/chat-completions).

### SambaNova Cloud

- OpenAI-compatible API: `https://api.sambanova.ai/v1/chat/completions`; authenticated catalog at `/v1/models`.
- The current plans page requires new accounts to add a payment
  method and purchase credits before first requests. Integration is therefore classified `PAID`, not `TRIAL_ONLY`.
- The published Free Tier table lists per-model limits; at verification date several models showed 20 RPM, 20 RPD, and 200,000 TPD. Read the live table.
- A user may create multiple keys, but all share user, credit, and limits. Rotation does not multiply the trial.

Official sources: [plans](https://cloud.sambanova.ai/plans), [keys and URLs](https://docs.sambanova.ai/docs/en/get-started/api-keys-urls), [limits](https://docs.sambanova.ai/docs/en/models/rate-limits), [models](https://docs.sambanova.ai/docs/en/models/sambacloud-models).

### Alibaba Cloud Model Studio / DashScope

- URL and key are tied to region. For international trials in Singapore, current documentation uses `https://trial.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1`; other accounts use the regional base indicated in the console.
- Free quotas are per model and region, typically promotional for 90 days, and shared between the main account and its RAM users. They only cover modalities specified in the table; batch, fine-tuning, or deployment are not covered by free real-time inference.
- There is no documented general OpenAI-compatible `/models` catalog. The official model/pricing list and regional console are authoritative.
- If the account has billing enabled, **Free Quota Only** must be activated to stop calls when quota is exhausted; otherwise billing may begin. For safety, inference requires both `include_trials=True` and `options.free_quota_only_confirmed = true`; listing the snapshot does not authorize a call.

Official sources: [new free quota](https://www.alibabacloud.com/help/en/model-studio/new-free-quota), [pricing and quota per model](https://www.alibabacloud.com/help/en/model-studio/model-pricing), [base URLs](https://www.alibabacloud.com/help/en/model-studio/base-url), [models](https://www.alibabacloud.com/help/en/model-studio/models).

### Fireworks AI

- OpenAI-compatible chat at `https://api.fireworks.ai/inference/v1/chat/completions`.
- A new account receives 1 USD once. Without a payment method, the account is
  suspended when exhausted. With purchased credits, auto-reload, or a postpaid
  contract, usage is no longer free.
- The correct serverless model catalog is obtained from the Management API: `GET https://api.fireworks.ai/v1/accounts/fireworks/models?filter=supports_serverless%3Dtrue`. Querying the Models API does not consume credits.
- That catalog also contains embeddings and rerankers. The implementation only
  returns entries that declare conversation template/configuration or
  tool support, and excludes known non-chat types.
- All serverless models consume balance; they are not labeled as
  intrinsically free. They are classified `TRIAL_ONLY` and only enabled with
  `include_trials=True`,
  `options.trial_credit_remaining_confirmed = true`, and
  `options.no_payment_method_confirmed = true`.

Official sources: [end of initial credit](https://docs.fireworks.ai/faq-new/billing-pricing/what-happens-when-i-finish-my-1-dollar-credit), [pricing](https://fireworks.ai/pricing), [serverless model detection](https://docs.fireworks.ai/faq-new/models-inference/how-to-check-if-a-model-is-available-on-serverless).

### Scaleway Generative APIs

- **API:** OpenAI-compatible at `https://api.scaleway.ai/v1`, with
  `/chat/completions` and `/models`.
- **Trial:** each new customer receives the first 1,000,000 Serverless tokens at
  no cost. It is an initial allocation, not a monthly quota.
- **Economic risk:** from token 1,000,001 billing is automatic and
  Scaleway documents that no configurable threshold shuts off the service.
  Integration is therefore excluded from `auto`, classified `TRIAL_ONLY`, and
  requires `include_trials=True`,
  `options.free_tier_remaining_confirmed = true`, and
  `options.paid_overage_risk_confirmed = true`. It also requires
  `allow_paid=True`: a single request may cross the free threshold, so
  it is incompatible with a zero-cost promise.
- **Discovery:** `/models` substantiates that a model is available, but
  also includes audio and embeddings. The library intersects it with a
  dated snapshot of Serverless chat-compatible models; it cannot know
  remaining balance from that endpoint.

Official sources: [FAQ and Free Tier operation](https://www.scaleway.com/en/docs/generative-apis/faq/), [official API](https://www.scaleway.com/en/developers/api/generative-apis), [pricing](https://www.scaleway.com/en/pricing/model-as-a-service/).

### AI21 Studio

- **Trial:** a new account receives 10 USD credit for three months.
  When exhausted or expired, AI21 requires billing data to continue.
- **API:** OpenAI-compatible chat at
  `https://api.ai21.com/studio/v1/chat/completions`.
- **Discovery:** AI21 does not document a model listing endpoint. The
  library returns a short official snapshot of `jamba-large` and `jamba-mini`;
  when evidence expires both become `UNKNOWN`.
- **Security:** classified `TRIAL_ONLY`, non-production, and excluded from `auto`.
  Requires `include_trials=True`,
  `options.trial_credit_remaining_confirmed = true`, and
  `options.no_billing_information_confirmed = true`.

Official sources: [credit and billing](https://docs.ai21.com/docs/usage-cost), [Jamba models](https://docs.ai21.com/docs/jamba-foundation-models), [chat API](https://docs.ai21.com/reference/jamba-1-6-api-ref).

### Replicate

- There is no uniform chat endpoint. Official models run with `POST https://api.replicate.com/v1/models/{owner}/{name}/predictions`; others use a version at `POST /v1/predictions`.
- `GET /v1/models` and `GET /v1/search?query=...` discover models, but do not guarantee free usage.
- Replicate allows running certain models free "for a bit" before requesting billing, without a universal contractual amount or catalog. Sufficient evidence is real account enablement and the model's official page; an inference probe must never run automatically because it may consume credit.
- Predictions are usually asynchronous and require polling or webhook; streaming depends on the model. The adapter must reflect these differences, not fake OpenAI semantics.

Official sources: [billing](https://replicate.com/docs/topics/billing/), [HTTP API](https://replicate.com/docs/reference/http).

## Deliberately excluded providers

### DeepSeek API

The direct API (`https://api.deepseek.com`, with `/chat/completions` and `/models`) bills per token and returns insufficient balance error when there is no credit. Free access to DeepSeek's web or app is not an API free tier. A DeepSeek model may appear free through another provider, but that does not enable the direct adapter.

Official sources: [pricing](https://api-docs.deepseek.com/quick_start/pricing), [chat](https://api-docs.deepseek.com/api/create-chat-completion), [models](https://api-docs.deepseek.com/api/list-models).

### Together AI

Together removed the free trial; since June 1, 2026 new accounts need to purchase at least 5 USD in credit. The API (`https://api.together.xyz/v1`) keeps `/chat/completions` and `/models`, but must not be part of the free router.

Official sources: [free tier and billing change](https://support.together.ai/articles/1862638756-changes-to-free-tier-and-billing-july-2025), [credits](https://docs.together.ai/docs/billing-credits), [models](https://docs.together.ai/reference/models), [chat](https://docs.together.ai/reference/chat-completions).

### Nebius Token Factory

Nebius delivers an initial 1 USD credit, but requires a card and may charge it
automatically if balance goes negative or a threshold is reached. In addition,
some models require deposit and `/models` does not provide a contractual mark
proving a specific model accepts promotional credit. Therefore,
although the API is OpenAI-compatible, it is not integrated in the free router.

Official sources: [billing](https://docs.tokenfactory.nebius.com/other-capabilities/billing-new), [models](https://docs.tokenfactory.nebius.com/api-reference/models/list-models), [terms](https://docs.tokenfactory.nebius.com/legal/terms-of-service).

### Pollinations

The unified API charges each generation in Pollen. Quest rewards allow
obtaining balance without a card, but they are promotional and do not constitute a
guaranteed automatic allocation; `paid_only=false` only means the
model may spend Quest Pollen. Because a call may exhaust that balance and
continue against paid Pollen, the catalog does not allow safe free authorization
and integration is excluded.

Official sources: [Pollen FAQ](https://github.com/pollinations/pollinations/blob/main/enter.pollinations.ai/POLLEN_FAQ.md), [API and models](https://github.com/pollinations/pollinations/blob/main/APIDOCS.md).

## Retired service: GitHub Models

GitHub announced full retirement of GitHub Models on **July 30, 2026**, with
prior *brownouts* on July 16 and 23 and closure to new customers before
that date. Although some existing customers may reach the historical
endpoints until then
(`https://models.github.ai/inference/chat/completions`
and `https://models.github.ai/catalog/models`), no new integration should be created
or used in automatic selection. The executable registry does not contain
GitHub Models; configuring it is rejected as an unknown provider.

Official sources: [retirement announcement](https://github.blog/changelog/2026-07-01-github-models-is-being-fully-retired-on-july-30-2026/), [historical inference](https://docs.github.com/en/rest/models/inference), [historical catalog](https://docs.github.com/en/rest/models/catalog).

## Implications for multiple keys

A key list improves availability only when credentials belong to truly independent quotas and usage complies with provider terms. Limits usually aggregate by account, project, or organization:

| Usual scope | Examples |
|---|---|
| Project | Gemini |
| Organization/team | Groq, Cerebras, Mistral, Vercel, Scaleway |
| Account/user | OpenRouter, LLM7, Hugging Face, Ollama Cloud, ModelScope, SiliconFlow, SambaNova, AI21 |
| Cloudflare account | Workers AI |
| Region, project, or service | DashScope, IBM watsonx.ai |

Therefore an explicit `quota_group` may be assigned to each key:

```toml
[providers.ibm]
enabled = true

[providers.ibm.options]
lite_plan_confirmed = true

[[providers.ibm.credentials]]
api_key = "env:IBM_ACCOUNT_A_KEY"
quota_group = "ibm-project-a"
project_id = "PROJECT_A_ID"

[[providers.ibm.credentials]]
api_key = "env:IBM_ACCOUNT_B_KEY"
quota_group = "ibm-project-b"
project_id = "PROJECT_B_ID"
```

`api_keys` remains the simplest format when all keys
share context: the provider's `quota_group` and `options` apply to
all. `[[providers.<name>.credentials]]` profiles allow combining
`api_key`, group, and credential-bound options, such as Cloudflare's `account_id` or IBM's `project_id`.

A 429 response cools the shared group; adding ten keys from the same
project does not yield ten times the quota. `base_url` and therefore region
remain global configuration for the provider block: all its profiles
must point to the same regional endpoint. The library may use credentials from
several legitimate accounts provided by the user, but must not create
accounts, bypass anti-abuse controls, or promise that practice is permitted
by each service. The user remains responsible for terms, licenses,
data residency, and commercial use.
