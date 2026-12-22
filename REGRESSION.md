# Six regression checks for a model gateway

A successful HTTP response can still contain incomplete text. A service can accept connections while the requested model is missing. These tests exercise the difference using synthetic requests, a real SDK with a mock transport, and temporary SQLite storage.

## Reproduce the baseline

From a fresh source checkout, install the [dependencies](requirements.txt) in a virtual environment and run

```sh
python -B -m unittest discover -s tests
```

The v0.2.0 suite contains 40 tests. No provider credentials or running model are needed. The six controls below are deliberately injected faults used to check those tests. They are not reports of six production incidents.

## Check one fault at a time

In a separate copy of the source, make exactly one substitution from the table. Run the indicated test using its name after `-k`. Start from an unchanged copy for the next case.

```sh
python -B -m unittest discover -s tests -p test_public_text.py -k test_incomplete_output
```

For example, the incomplete-output fixture returns text and an incomplete status. The unmodified gateway returns HTTP 502. Omitting the status check returns HTTP 200 and causes the assertion to fail.

| Fault | File under llm_gateway/ | Replace | With | Expected failing test |
|---|---|---|---|---|
| Accept any installed model even when the requested model is missing. | [backends/ollama.py](llm_gateway/backends/ollama.py) | `self.default_model in (item.get("name"), item.get("model"))` | `bool(item.get("name"))` | `test_readiness_requires_the_configured_model` |
| Report zero cache hits even when the provider returned four. | [backends/openai_responses.py](llm_gateway/backends/openai_responses.py) | `cache_hit_tokens=cached` | `cache_hit_tokens=0` | `test_sdk_wire_contract_usage_and_metadata` |
| Return an incomplete response as a success. | [backends/openai_responses.py](llm_gateway/backends/openai_responses.py) | `result.status != "completed" or result.error` | `result.error` | `test_incomplete_output` |
| Charge the actual amount on top of the reservation. | [core/daily_tokens.py](llm_gateway/core/daily_tokens.py) | `day, actual - reserved, False` | `day, actual, False` | `test_concurrent_reservations_restart_and_settlement` |
| Clear usage counters on startup instead of restoring the snapshot. | [core/token_store.py](llm_gateway/core/token_store.py) | `self._read_snapshot()` | `self._buckets.clear()` | `test_snapshot_restores_once_and_leaves_legacy_export_untouched` |
| Charge output tokens at the input rate. | [core/token_store.py](llm_gateway/core/token_store.py) | `bucket.completion_tokens * output_rate` | `bucket.completion_tokens * input_rate` | `test_cost_is_computed_per_model` |

These cases check known behavior. To evaluate a new test generator, keep separate faults out of its input, run its proposed tests on both clean and modified implementations, and inspect every failure. Report false alarms on clean code alongside the number of detected faults.
