"""Exercise the real ASGI lifespan, OpenAI SDK and SQLite without provider I/O."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import httpx
import httpx2
from openai import AsyncOpenAI
import yaml

from llm_gateway import app as gateway
from llm_gateway.backends.ollama import OllamaBackend
from llm_gateway.config import load_config
from llm_gateway.core.daily_tokens import BudgetExceeded, DailyTokens
from llm_gateway.core.token_store import TokenStore


ROOT = Path(__file__).resolve().parents[1]
HEADERS = {"X-API-Key": "gateway-fixture"}
BODY = {"text": "synthetic input", "information_class": "public", "max_output_tokens": 64}


class PublicTextTests(unittest.TestCase):
    def setUp(self):
        stack = self.stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(TemporaryDirectory()))
        self.file = self.folder / "test.yaml"
        self.ledger = self.folder / "budget.sqlite"
        stack.enter_context(patch.dict(os.environ, {
            "LLM_GATEWAY_API_KEY": HEADERS["X-API-Key"], "OPENAI_API_KEY": "provider-fixture",
            "LLM_GATEWAY_CONFIG": str(self.file),
        }, clear=True))
        self.config = yaml.safe_load((ROOT / "config.yaml").read_text())
        self.config["token_accounting"]["stats_file"] = str(self.folder / "stats.jsonl")
        self.config["prompt_logging"]["log_dir"] = str(self.folder / "logs")
        self.config["role_cards"]["card_dir"] = str(ROOT / "data" / "role_cards")
        self.config["openai_responses"] = {
            "model": "demo-model", "daily_tokens": 1800, "ledger": str(self.ledger),
        }
        self.requests = []
        self.scenario = "ok"

        def sdk(**options):
            self.assertEqual(options["max_retries"], 0)
            return AsyncOpenAI(**options)

        transport = httpx2.MockTransport(self.reply)
        real_client = httpx2.AsyncClient
        def make_client(**options):
            self.assertFalse(options["follow_redirects"])
            return real_client(transport=transport, **options)

        stack.enter_context(patch("llm_gateway.backends.openai_responses.httpx2", SimpleNamespace(AsyncClient=make_client)))
        stack.enter_context(patch("llm_gateway.backends.openai_responses.AsyncOpenAI", sdk))
        self.chat = stack.enter_context(patch.object(OllamaBackend, "call", new_callable=AsyncMock))

    def start(self):
        self.file.write_text(yaml.safe_dump(self.config))
        return self.stack.enter_context(TestClient(gateway.app))

    def reply(self, request):
        self.requests.append(request)
        if self.scenario == "redirect":
            return httpx2.Response(307, headers={"location": "https://example.invalid/other"})
        if self.scenario == "timeout":
            raise httpx2.ReadTimeout("upstream private detail", request=request)
        if self.scenario == "error":
            return httpx2.Response(503, json={"error": {"message": "upstream private detail"}})
        if self.scenario == "policy":
            return httpx2.Response(400, json={"error": {
                "message": "upstream private detail", "code": "content_policy_violation",
            }})
        part = {"type": "output_text", "text": "synthetic output", "annotations": []}
        if self.scenario == "refused":
            part = {"type": "refusal", "refusal": "upstream private detail"}
        return httpx2.Response(200, json={
            "id": "resp_example", "object": "response", "model": "demo-model",
            "created_at": 1700000000, "error": None,
            "status": "incomplete" if self.scenario in ("short", "filter") else "completed",
            "incomplete_details": {"reason": "content_filter"} if self.scenario == "filter" else None,
            "output": [{"id": "msg_example", "type": "message", "status": "completed",
                        "role": "assistant", "content": [part]}],
            "usage": None if self.scenario == "unmetered" else {
                "input_tokens": 12, "input_tokens_details": {"cached_tokens": 4},
                "output_tokens": 9, "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 21,
            },
        })

    def post(self, client, **changes):
        return client.post("/responses/text", json={**BODY, **changes}, headers=HEADERS)

    def test_sdk_wire_contract_usage_and_metadata(self):
        self.config["prompt_logging"]["include_content"] = True
        client = self.start()
        response = self.post(client)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["content"], "synthetic output")
        self.assertEqual(response.json()["usage"], {
            "prompt_tokens": 12, "completion_tokens": 9, "total_tokens": 21,
            "cache_hit_tokens": 4, "cache_miss_tokens": 8,
        })
        self.assertEqual(len(self.requests), 1)
        request = self.requests[0]
        self.assertEqual(str(request.url), "https://api.openai.com/v1/responses")
        self.assertEqual(request.headers["authorization"], "Bearer provider-fixture")
        self.assertEqual(json.loads(request.content), {
            "model": "demo-model", "input": BODY["text"], "store": False, "max_output_tokens": 64,
        })
        total = client.get("/stats", headers=HEADERS).json()["total"]
        self.assertEqual(total["total_tokens"], 21)
        self.assertIsNone(total["estimated_cost_usd"])
        logs = list((self.folder / "logs").glob("*.jsonl"))
        self.assertTrue(logs)
        logged = logs[0].read_text()
        self.assertIn("openai_responses", logged)
        for value in ("synthetic input", "synthetic output", "provider-fixture", "gateway-fixture"):
            self.assertNotIn(value, logged)
        self.chat.assert_not_called()

    def test_authentication_and_shape_precede_io(self):
        client = self.start()
        self.assertEqual(client.post("/responses/text", json=BODY).status_code, 401)
        self.assertEqual(client.post("/responses/text", json={"text": "x"}, headers=HEADERS).status_code, 422)
        for changes in ({"information_class": "private"}, {"session_id": "x"}, {"tools": []},
                        {"stream": True}, {"role_card": "x"}, {"model": "other"}, {"text": " "},
                        {"max_output_tokens": 0}, {"max_output_tokens": 4097}, {"text": "x" * 32769}):
            with self.subTest(field=next(iter(changes))):
                invalid = self.post(client, **changes)
                self.assertEqual(invalid.status_code, 422)
                self.assertNotIn("synthetic input", invalid.text)
        self.assertFalse(self.ledger.exists())
        self.assertEqual(self.requests, [])
        self.chat.assert_not_called()

    def assert_no_replay(self, scenario, status):
        self.scenario = scenario
        response = self.post(self.start())
        self.assertEqual(response.status_code, status, response.text)
        self.assertNotIn("upstream private detail", response.text)
        self.assertNotIn("synthetic output", response.text)
        self.assertEqual(len(self.requests), 1)
        self.chat.assert_not_called()

    def test_refusal(self):
        self.assert_no_replay("refused", 403)

    def test_content_filter(self):
        self.assert_no_replay("filter", 403)

    def test_http_policy_denial(self):
        self.assert_no_replay("policy", 403)

    def test_incomplete_output(self):
        self.assert_no_replay("short", 502)

    def test_no_redirect(self):
        self.assert_no_replay("redirect", 502)

    def test_transport_timeout(self):
        self.assert_no_replay("timeout", 502)

    def test_upstream_fault_holds_reservation(self):
        self.scenario = "error"
        client = self.start()
        with self.assertLogs("llm-gw.server", level="WARNING") as logs:
            response = self.post(client)
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("upstream private detail", response.text + str(logs.output))
        self.assertEqual(self.post(client).status_code, 429)
        self.assertEqual(len(self.requests), 1)
        self.chat.assert_not_called()

    def test_missing_usage_holds_reservation(self):
        self.scenario = "unmetered"
        client = self.start()
        self.assertEqual(self.post(client).status_code, 200)
        self.assertEqual(self.post(client).status_code, 429)
        self.assertEqual(len(self.requests), 1)

    def test_budget_refuses_before_provider_io(self):
        self.config["openai_responses"]["daily_tokens"] = 100
        self.assertEqual(self.post(self.start()).status_code, 429)
        self.assertFalse(self.requests)
        self.chat.assert_not_called()

    def test_default_is_disabled_even_if_key_is_present(self):
        del self.config["openai_responses"]
        client = self.start()
        self.assertEqual(self.post(client).status_code, 503)
        self.assertEqual(client.get("/health").status_code, 200)
        self.assertNotIn("localStorage", client.get("/usage").text)
        self.assertEqual(client.get("/usage/sources").status_code, 401)
        self.assertIsNotNone(gateway._role_card_registry.get("demo-reviewer"))
        self.assertFalse(self.requests)

    def test_credentials_must_be_supplied_by_the_operator(self):
        self.file.write_text("api_key: ignored\n")
        for invalid in ("", "  "):
            with patch.dict(os.environ, {"LLM_GATEWAY_API_KEY": invalid}):
                with self.assertRaises(ValueError):
                    load_config()
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                self.start()

    def test_chat_never_selects_the_public_text_client(self):
        self.config["retry"] = {"max_attempts": 1}
        self.chat.side_effect = RuntimeError("upstream private detail")
        response = self.start().post("/chat", headers=HEADERS, json={
            "messages": [{"role": "user", "content": "local only"}], "caller": "public/text",
        })
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("upstream private detail", response.text)
        self.assertEqual(len(self.requests), 0)
        self.chat.assert_awaited_once()

    def test_readiness_requires_the_configured_model(self):
        client = self.start()
        self.assertEqual(client.get("/ready").status_code, 401)
        for model, status in [("other", 503), ("qwen2.5:7b", 200)]:
            reply = httpx.Response(200, request=httpx.Request("GET", "http://localhost/api/tags"),
                                   json={"models": [{"name": model}]})
            with patch.object(httpx.AsyncClient, "get", new_callable=AsyncMock, return_value=reply):
                self.assertEqual(client.get("/ready", headers=HEADERS).status_code, status)
        self.assertEqual(self.requests, [])


class AccountingTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_reservations_restart_and_settlement(self):
        with TemporaryDirectory() as folder:
            path = str(Path(folder) / "ledger.sqlite")
            ledgers = [DailyTokens(path, 2000) for _ in range(2)]
            results = await asyncio.gather(*(ledger.reserve("hi", 80) for ledger in ledgers),
                                           return_exceptions=True)
            self.assertEqual(sum(isinstance(r, BudgetExceeded) for r in results), 1)
            day, reserved = next(r for r in results if isinstance(r, tuple))
            with self.assertRaises(BudgetExceeded):
                await DailyTokens(path, 2000).reserve("hi", 80)
            await ledgers[0].settle(day, reserved, 25)
            await DailyTokens(path, 2000).reserve("hi", 80)
            db = sqlite3.connect(path)
            try:
                self.assertEqual(db.execute("SELECT tokens FROM daily").fetchone()[0], 25 + reserved)
            finally:
                db.close()

    async def test_snapshot_restores_once_and_leaves_legacy_export_untouched(self):
        with TemporaryDirectory() as folder:
            old = Path(folder) / "stats.jsonl"
            old.write_text("original export")
            for count in (1, 2):
                store = TokenStore(stats_file=str(old))
                store.start_flush_loop()
                try:
                    await store.record("demo", "example", 5, 1)
                    self.assertEqual((await store.get_stats())["total"]["total_tokens"], count * 6)
                finally:
                    await store.shutdown()
            self.assertEqual(old.read_text(), "original export")
            snapshot = json.loads(Path(str(old) + ".snapshot.json").read_text())
            self.assertEqual(len(snapshot["buckets"]), 1)
            self.assertEqual(snapshot["buckets"][0]["calls"], 2)

    async def test_malformed_snapshot_is_preserved(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "stats.json"
            original = '{"version":1,"buckets":[{}]}'
            path.write_text(original)
            with self.assertRaises(ValueError):
                TokenStore(stats_file=str(path)).start_flush_loop()
            self.assertEqual(path.read_text(), original)

    async def test_cost_is_computed_per_model(self):
        store = TokenStore(pricing={"one": {"input_per_1m": 2, "output_per_1m": 5},
                                   "two": {"input_per_1m": 3, "output_per_1m": 1}})
        for model in ("one", "two"):
            await store.record("demo", model, 100, 100)
        self.assertEqual((await store.get_stats())["total"]["estimated_cost_usd"], 0.0011)
        await store.record("demo", "unknown", 1, 1)
        self.assertIsNone((await store.get_stats())["total"]["estimated_cost_usd"])
