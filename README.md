# LLM Gateway

Run a local chat backend and expose a separate, opt-in path for public text. The two paths share usage reporting. A failed text request never becomes a second request to another model.

```
POST /chat             → router → configured chat backend(s) → chat or SSE
POST /responses/text   → single public input → daily ledger → OpenAI Responses
                                              ↓
                              token counts and latency → /stats and /usage
```

This is a Python 3.11+ FastAPI service for a single trusted operator. Run one worker per data directory. Start on loopback. All clients with a gateway key share the same privileges, including access to logs and any enabled sessions.

## Try it offline

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

The suite uses synthetic fixtures, SQLite, an in-process ASGI client and a mock HTTP transport for the real OpenAI SDK. No account, GPU or provider key is needed for the tests. Start with [the boundary tests](tests/test_public_text.py). The [regression guide](REGRESSION.md) walks through six faults you can reproduce locally.

## Start locally

The sample [config.yaml](config.yaml) points to Ollama on loopback. Install the configured model or change both default model fields to an available tag. The gateway can start without a running model. The readiness check will fail until it finds the configured tag.

```sh
export LLM_GATEWAY_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m uvicorn llm_gateway.app:app --host 127.0.0.1 --port 8525
```

In a shell with the same environment, try

```sh
curl -fsS http://127.0.0.1:8525/health
curl -fsS http://127.0.0.1:8525/ready -H "X-API-Key: $LLM_GATEWAY_API_KEY"
curl -fsS http://127.0.0.1:8525/chat \
  -H "X-API-Key: $LLM_GATEWAY_API_KEY" -H "Content-Type: application/json" \
  -d '{"caller":"demo/review","messages":[{"role":"user","content":"Suggest a test for a counter reset."}]}'
```

Keep the gateway key separate from model-provider keys. Place custom YAML outside the checkout, or use an ignored `config.local.yaml` selected with `LLM_GATEWAY_CONFIG`. The server reads configuration at startup.

## Translating a daily digest with Fairing

[Fairing](https://github.com/ruoyitalk/fairing) builds an English reading list and can add Chinese titles and summaries. Its [translator](https://github.com/ruoyitalk/fairing/blob/434e78f1e3279e2747f2e76f9a292f690e43581e/fairing/translator.py#L107-L167) sends titles and excerpts from up to 25 articles per request. If a request fails or the model returns the wrong number of translations, Fairing keeps the English originals for that batch.

The [client](https://github.com/ruoyitalk/fairing/blob/434e78f1e3279e2747f2e76f9a292f690e43581e/fairing/translator.py#L65-L97) calls `POST /chat` with a gateway key and the label `fairing/translation`. The gateway selects the backend, so you can switch models without changing Fairing or giving it a provider key. In `/usage`, filter by `fairing/translation` to see token use for the translation step.

Fairing selects only articles marked public before sending them. The `/chat` route does not enforce that filter. This integration works with the optional OpenAI Responses route disabled.

## Send one public text request

The `openai_responses` section is disabled by default. Add this top-level mapping to your local copy, replace the model placeholder with a model your account can use, supply `OPENAI_API_KEY` through the process environment and restart. The example limit is a local policy choice.

```yaml
openai_responses:
  model: "<your-model-id>"
  daily_tokens: 100000
  ledger: "data_runtime/budget.sqlite3"
  max_concurrent: 2
  timeout: 60
```

The following command makes a billable request when enabled. Use only material you are allowed to send.

```sh
curl -fsS http://127.0.0.1:8525/responses/text \
  -H "X-API-Key: $LLM_GATEWAY_API_KEY" -H "Content-Type: application/json" \
  -d '{"information_class":"public","text":"Give one example of a SQL LEFT JOIN.","max_output_tokens":256}'
```

The endpoint accepts one nonblank string up to 32,768 characters, a required `public` declaration and a 16–4,096 output token limit (default 512). The caller classifies the input. There is no automatic redaction. Requests with chat history, tools, streaming, custom models or other extra fields are rejected. The response uses the gateway's `ChatResponse` shape. Use the gateway schema when calling this endpoint.

| Outcome | HTTP | What happens |
|---|---:|---|
| Invalid or missing gateway key on a valid request | 401 | No provider call |
| Invalid shape or missing public declaration | 422 | No provider call |
| Route disabled | 503 | No provider call |
| Reservation would exceed the daily estimate | 429 | No provider call |
| Explicit refusal or content filter | 403 | No replay |
| Timeout, incomplete result or provider failure | 502 | No automatic retry or fallback |
| Completed text | 200 | Text and normalized usage |

The SDK sends `store=False` to the [Responses API](https://developers.openai.com/api/reference/python/resources/responses/methods/create). This setting does not guarantee zero retention. Review [OpenAI data controls](https://developers.openai.com/api/docs/guides/your-data/). The text route only passes metadata to the gateway logger. Keep SDK debug logging off and review proxy logging separately.

### How the ledger works

Before sending, a SQLite transaction reserves UTF-8 input bytes plus 1,024 framing tokens plus the requested output limit. The estimate can reject a request whose actual cost would fit. Reported input and output tokens replace the reservation on the original UTC day, including measured refusals. Unknown usage leaves the reservation in place, including after a restart. Actual usage can exceed the estimate. The ledger controls admission in tokens. It does not enforce a dollar cap. Keep the ledger on persistent local storage. The ledger and success-only dashboard totals can differ.

## Chat configuration and API

`/chat` uses its own request schema and provider list. `caller` is a routing label, never proof of identity. Only add providers and fallback destinations that may receive the entire chat. Set `fallback_chain: []` explicitly to disable cross-provider failover. If the field is omitted, the legacy router considers all configured chat backends. When using an OpenAI-compatible Chat Completions service, a replacement chat configuration might look like this

```yaml
backends:
  compatible:
    type: openai_compat
    api_key_env: DEEPSEEK_API_KEY
    base_url: https://api.deepseek.com
    default_model: deepseek-v4-flash
default_backend: compatible
default_model: deepseek-v4-flash
routing_rules: []
fallback_chain: []
```

For routing rules, list `caller_pattern`, `backend`, `model` and `fallback_allowed` in first-match order. A chat model override is allowed. Set `stream: true` for server-sent events. The chat path supports tool schemas, response formats and optional sessions. See the [chat examples](CHAT_API.md) and the generated schema at `/docs`.

| Path | Scope |
|---|---|
| `GET /health` | Public liveness, no model request |
| `GET /ready` | Probes the default chat model listing with a five-second timeout. It does not test generation or the optional Responses route |
| `GET /status` | Chat backend configuration, circuit state and per-process counters |
| `GET /stats` | Successful calls grouped by caller or model, using UTC day buckets |
| `GET /usage` | Public HTML shell. The page keeps credentials and filters in memory only |
| `GET /usage/sources`, `GET /logs` | Authenticated metadata. Service and source both use the caller prefix |
| `/sessions`, `/role-cards` | Optional SQLite history and prompt presets |

API operations and data require `X-API-Key`. Keep labels free of sensitive information. Content previews and sessions are off by default. Enabling sessions stores chat history independently of log settings. Use only one worker for the statistics snapshot. An 8 MiB limit applies to snapshot reads and writes. Old or invalid snapshots require inspection. A malformed file stops startup so that the original is preserved. Prices are optional per-model values in USD per million tokens, under `pricing.<model>.input_per_1m` and `output_per_1m`. If any model is missing rates the aggregate cost is `null`.

## Upgrading

* Set `LLM_GATEWAY_API_KEY` in the runtime environment. YAML gateway keys are ignored. Replace any shared example key and clear previously stored site data for the old dashboard origin.
* Copy provider choices into local configuration. The template now defaults to local Ollama, with no second provider. Explicitly re-enable sessions if needed and review retained files before reuse.
* Replace application-specific presets with your own. An example lives at [demo-reviewer.yaml](data/role_cards/demo-reviewer.yaml).
* Old JSONL statistics exports stay untouched. A configuration ending in `.jsonl` writes a new sibling `.snapshot.json` file. Historical totals are not imported. Budget state is separate.
* A container sees its own loopback address. For Docker, build the image from a clean source tree, mount local configuration read-only, bind the service to host loopback, and mount separate writable directories for `logs` and `data_runtime`. Keep local configuration and secrets out of the image.

[MIT license](LICENSE)
