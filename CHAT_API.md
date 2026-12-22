# Chat API examples

These are optional features. Enable sessions and configure the relevant model before using the full examples. See [setup](README.md) for the local default.

### POST /chat

Gateway inference endpoint.

**Request**
```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Summarize this article."}
  ],
  "model": "deepseek-v4-flash",
  "temperature": 0.7,
  "max_tokens": 800,
  "stream": false,
  "thinking": "disabled",
  "reasoning_effort": "high",
  "session_id": "sess_demo",
  "role_card": "demo-reviewer",
  "dimension_overrides": {
    "scenario": "You are advising on deployment design."
  },
  "response_format": {
    "type": "json_object"
  },
  "caller": "myapp/summarizer"
}
```

- **`model`** — optional, defaults to `default_model` in `config.yaml`
- **`caller`** — optional, conventionally `module/subtype`, used for routing and accounting
- **`stream`** — optional, when `true` the gateway returns `text/event-stream`
- **`thinking`** — optional DeepSeek V4 switch: `"enabled"` / `"disabled"`
- **`reasoning_effort`** — optional DeepSeek V4 thinking effort: `"high"` or `"max"`; compatibility values `"low"`, `"medium"`, and `"xhigh"` are accepted and mapped by DeepSeek
- **`session_id`** — optional, enables persistent history when present
- **`role_card`** — optional, injects a reusable persona; with `session_id` it also binds the session to that card
- **`dimension_overrides`** — optional per-request role-card overrides, e.g. `scenario`, `constraints`
- **`append_history`** — optional, defaults to `true`; when `false`, the turn is not written back into session history
- **`response_format`** — optional structured-output mode:
  - `{"type":"text"}` or omitted
  - `{"type":"json_object"}`
  - `{"type":"json_schema","json_schema":{"name":"...", "schema": {...}, "strict": true}}`
- Use the documented request fields. Unsupported fields may be ignored.

**Response (200)**
```json
{
  "content": "The article discusses...",
  "model": "deepseek-v4-flash",
  "usage": {
    "prompt_tokens": 1234,
    "completion_tokens": 456,
    "total_tokens": 1690
  },
  "latency_ms": 1823,
  "response_format_type": "json_object",
  "session_id": "sess_demo",
  "role_card": "demo-reviewer",
  "caller": "myapp/summarizer",
  "backend": "deepseek"
}
```

### Session and Role Card Notes

- `role_card` without `session_id` is **stateless**: the card is compiled into a deterministic system prompt for that request only
- `session_id` enables SQLite-backed history reuse, so callers only need to send the new turn instead of full prior context
- new sessions must be created with a `role_card`, either explicitly via `POST /sessions` or implicitly on first `/chat` with `session_id + role_card`
- an existing session is bound to its original `role_card` and `caller`
- session history stores non-system messages only; the role-card system prompt is rebuilt each turn

### Structured Output Notes

- `openai_compat` backends currently support `text` and `json_object`
- `ollama` supports `text`, `json_object`, and `json_schema`
- If the routed backend chain cannot satisfy the requested `response_format`,
  the gateway returns HTTP 400 with `error="unsupported_response_format"`

### Streaming Notes

- `stream=true` returns Server-Sent Events with normalized gateway events
- Event types currently include:
  - `message_start`
  - `text_delta`
  - `tool_call_start`
  - `tool_args_delta`
  - `structured_partial`
  - `usage`
  - `done`
  - `error`
- Fallback is only attempted before the first streamed event is emitted
- Incremental JSON parsing is best-effort only: raw deltas always remain the
  source of truth if provider chunk formats change

**Streaming Example:**
```text
data: {"type":"message_start"}

data: {"type":"text_delta","delta":"{"}

data: {"type":"structured_partial","structured_target":"message","structured_value":{"title":null}}

data: {"type":"done","stop_reason":"stop","backend":"deepseek","model":"deepseek-v4-flash"}
```

### GET /logs

Recent call records. Supply the gateway key.

Query params:
- `limit` — default 20, max 100
- `caller` — filter by caller prefix
- `since` — ISO 8601 timestamp

```json
{
  "logs": [
    {
      "ts": "2026-04-10T13:55:01Z",
      "caller": "myapp/summarizer",
      "session_id": "sess_demo",
      "role_card": "demo-reviewer",
      "model": "deepseek-v4-flash",
      "backend": "deepseek",
      "stream": true,
      "response_format_type": "json_object",
      "prompt_tokens": 1234,
      "completion_tokens": 456,
      "cache_hit_tokens": 768,
      "queue_wait_ms": 37,
      "tool_call_count": 0,
      "latency_ms": 1823,
      "status": "ok"
    }
  ]
}
```

---

### GET /usage/sources

Source-level usage analysis from persisted per-call logs. Use this when call
volume spikes and you need to identify which app/caller caused it. Supply the gateway key.

Query params:
- `since` — ISO 8601 timestamp or duration like `24h`, `7d` (default: `24h`)
- `caller` — optional caller prefix filter, e.g. `demo/`
- `limit` — default 20, max 100

```json
{
  "period": "2026-04-27T00:00:00Z / 2026-04-27T12:00:00Z",
  "total": {
    "calls": 238,
    "prompt_tokens": 98234,
    "completion_tokens": 28901,
    "total_tokens": 127135,
    "cache_hit_tokens": 61440
  },
  "by_service": [
    {
      "service": "demo",
      "calls": 184,
      "prompt_tokens": 80123,
      "completion_tokens": 21000,
      "total_tokens": 101123,
      "cache_hit_tokens": 55000,
      "avg_latency_ms": 1823.5,
      "first_seen": "2026-04-27T00:10:00Z",
      "last_seen": "2026-04-27T11:58:00Z",
      "top_callers": [
        {"caller": "demo/review", "total_tokens": 62000}
      ]
    }
  ],
  "by_source": [
    {
      "source": "demo",
      "calls": 184,
      "prompt_tokens": 80123,
      "completion_tokens": 21000,
      "total_tokens": 101123,
      "cache_hit_tokens": 55000,
      "avg_latency_ms": 1823.5,
      "first_seen": "2026-04-27T00:10:00Z",
      "last_seen": "2026-04-27T11:58:00Z",
      "top_callers": [
        {"caller": "demo/review", "total_tokens": 62000}
      ]
    }
  ],
  "by_caller": [],
  "by_model": [],
  "by_backend": [],
  "by_role_card": [],
  "by_session": [],
  "recent_heavy_calls": []
}
```

### GET /usage

Built-in visual usage dashboard. Open it in a browser, enter the API key, then
filter by time window and caller prefix. The page calls `/usage/sources` and
shows source/caller/model/role-card rankings plus recent heavy calls.

---

### Session APIs

Requires API Key.

```text
POST /sessions
{
  "session_id": "sess_demo",
  "role_card": "demo-reviewer",
  "caller": "myapp/summarizer",
  "dimension_overrides": {
    "scenario": "You are advising on deployment design."
  }
}
```

- `GET /sessions?caller=myapp/`
- `GET /sessions/{session_id}`
- `DELETE /sessions/{session_id}`

### Role Card APIs

Requires API Key.

- `GET /role-cards`
- `GET /role-cards/{name}` returns the card plus a compiled `system_prompt_preview`
