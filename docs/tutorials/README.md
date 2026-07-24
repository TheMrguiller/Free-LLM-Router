# Provider setup tutorials

Short, practical guides for each provider in the Free LLM Router registry (verified **23 July 2026**).

## How to use these tutorials

1. Copy or create a config: `free-llm init --path ./my-free-llm.toml`
2. Run interactive setup (keys + confirmation flags):  
   `free-llm --config ./my-free-llm.toml setup`
3. Or configure one provider at a time:  
   `free-llm --config ./my-free-llm.toml setup --provider <id>`
4. Check readiness: `free-llm --config ./my-free-llm.toml status`

Secrets go in `*.keys` files (gitignored) or env vars — not in the TOML you commit. See the [root README](../../README.md) for the full 5-minute setup.

Full provider matrix and official sources: [docs/providers.md](../providers.md).

---

## Recommended for beginners

Good first choices: automatic routing (where supported), no payment method, recurring free access.

| Provider | Tutorial |
|---|---|
| OpenRouter | [openrouter.md](openrouter.md) |
| Google Gemini | [gemini.md](gemini.md) |
| GroqCloud | [groq.md](groq.md) |
| Ollama (local / cloud) | [ollama.md](ollama.md) |
| LLM7.io | [llm7.md](llm7.md) |
| Z.AI | [zai.md](zai.md) |

---

## Recurring / plan

Monthly credits, plan quotas, or confirmation flags — usually excluded from `auto` until you opt in.

| Provider | Tutorial |
|---|---|
| Mistral | [mistral.md](mistral.md) |
| Cloudflare Workers AI | [cloudflare.md](cloudflare.md) |
| Vercel AI Gateway | [vercel.md](vercel.md) |
| Hugging Face Inference Providers | [huggingface.md](huggingface.md) |
| ModelScope API-Inference | [modelscope.md](modelscope.md) |
| SiliconFlow | [siliconflow.md](siliconflow.md) |
| IBM watsonx.ai Runtime | [ibm.md](ibm.md) |

---

## Trials

Welcome credits or evaluation keys — require `include_trials=true` on chat/find calls.

| Provider | Tutorial |
|---|---|
| Cerebras | [cerebras.md](cerebras.md) |
| Cohere | [cohere.md](cohere.md) |
| NVIDIA NIM | [nvidia.md](nvidia.md) |
| Fireworks AI | [fireworks.md](fireworks.md) |
| AI21 Studio | [ai21.md](ai21.md) |
| DashScope (Model Studio) | [dashscope.md](dashscope.md) |
| Scaleway Generative APIs | [scaleway.md](scaleway.md) |

---

## Paid / not for free routing

Not included in free `auto` routing. Use only with explicit `allow_paid=true` (SambaNova) or prefer another provider (DeepSeek).

| Provider | Tutorial |
|---|---|
| SambaNova Cloud | [sambanova.md](sambanova.md) |
| DeepSeek API (direct) | [deepseek.md](deepseek.md) |
