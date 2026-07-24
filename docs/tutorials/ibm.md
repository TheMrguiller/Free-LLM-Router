# IBM watsonx.ai Runtime (`ibm`)

## Free access

The **Lite** service plan includes **300,000 input+output tokens per month**. An IBM Cloud API key is exchanged for a short-lived IAM token at inference time. Evidence: [watsonx.ai Runtime catalog](https://cloud.ibm.com/catalog/services/watsonxai-runtime).

## 1. Get credentials

- Create an IBM Cloud account at [cloud.ibm.com](https://cloud.ibm.com/).
- Provision **watsonx.ai Runtime** on the **Lite** plan.
- Create a **project** and note its `project_id`.
- Create an IBM Cloud API key in the IBM Cloud IAM console.
- Choose a regional endpoint (default registry base: `https://us-south.ml.cloud.ibm.com`).

## 2. Enable in TOML

```toml
[providers.ibm]
enabled = true
base_url = "https://us-south.ml.cloud.ibm.com"

[providers.ibm.options]
lite_plan_confirmed = false

[[providers.ibm.credentials]]
api_key = "env:IBM_CLOUD_API_KEY"
quota_group = "ibm-project-a"
project_id = "YOUR_PROJECT_ID"
```

Set `lite_plan_confirmed = true` after confirming Lite plan in IBM Cloud. `project_id` is required per credential profile.

## 3. Store the key safely

```bash
free-llm --config ./my-free-llm.toml keys set ibm --confirm
# or setup:
free-llm --config ./my-free-llm.toml setup --provider ibm
```

Keys go to `ibm.keys` (gitignored). `project_id` and `base_url` stay in the TOML.

## 4. Verify

```bash
free-llm --config ./my-free-llm.toml status
free-llm --config ./my-free-llm.toml models ibm --refresh
free-llm --config ./my-free-llm.toml find 'llama'
```

## 5. Chat

```bash
free-llm --config ./my-free-llm.toml chat 'Hello' --model ibm:<model_id>
```

Excluded from `auto` by default. Pick a model from `models ibm --refresh`.

## Notes

- **Required options:** `project_id` (in credentials) and `lite_plan_confirmed`.
- Marked **non_production** — Lite may be deleted after 30 days of inactivity.
- Available models vary by **region** and project; set `base_url` to match your region.
- The API key is never sent to inference — only a cached IAM Bearer token.
