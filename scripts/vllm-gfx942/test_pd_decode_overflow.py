"""Exercise overflow routing with fake vLLM engines and real ASGI responses."""

import asyncio
import itertools
import json
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import httpx
from starlette.requests import ClientDisconnect

import disagg_proxy_multiturn_sse_lf as proxy


SSE = (
    'data: {"choices":[{"delta":{"content":"绿\u2028色"}}]}\r\n\r\n'
    'data: {"choices":[],"usage":{"prompt_tokens":73,"completion_tokens":3}}\n\n'
    'data: [DONE]\n\n'
).encode()
IMAGE = "data:image/png;base64,ZmFrZS1pbWFnZS1maXh0dXJl"
LOCAL_REPLY = {
    "id": "local",
    "choices": [{"index": 0, "message": {"tool_calls": [{"id": "tool-1"}],
                                        "reasoning_content": "look at the image"}}],
    "usage": {"prompt_tokens": 73, "completion_tokens": 3},
}
METRICS = (
    'vllm:num_requests_running{engine="0"} 61\n'
    'vllm:num_requests_waiting{engine="0"} 3\n'
    'vllm:kv_cache_usage_perc{engine="0"} 0.96\n'
)


class TrackedStream(httpx.AsyncByteStream):
    def __init__(self, *chunks):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    async def aclose(self):
        self.closed = True


class DecodeOverflowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.payloads = []
        self.metrics_calls = Counter()
        self.prefill_status = 200
        self.stream = None
        self.p = proxy.ServiceClient(
            httpx.AsyncClient(base_url="http://prefill:8100/v1", transport=httpx.MockTransport(self.p_reply)),
            "prefill", 8100, 0,
        )
        self.d = proxy.ServiceClient(
            httpx.AsyncClient(base_url="http://decode:8200/v1", transport=httpx.MockTransport(self.d_reply)),
            "decode", 8200, 0,
        )
        self.overflow = proxy.DecodeOverflow(proxy.OverflowConfig(max_local=2, d_waiting=2))
        state = proxy.app.state
        state.prefill_clients, state.decode_clients = [self.p], [self.d]
        state.prefill_iter, state.decode_iter = itertools.cycle([0]), itertools.cycle([0])
        state.overflow = self.overflow
        self.addAsyncCleanup(self.p.client.aclose)
        self.addAsyncCleanup(self.d.client.aclose)
        self.client = httpx.AsyncClient(
            base_url="http://proxy", transport=httpx.ASGITransport(app=proxy.app)
        )
        self.addAsyncCleanup(self.client.aclose)
        proxy.kv_cache = proxy.ConversationKVCache()
        self.load(p_running=0, p_waiting=0)

    def load(self, d_kv=0.5, d_running=60, d_waiting=0, p_running=0, p_waiting=0, p_kv=0.1, age=0):
        at = time.monotonic() - age
        self.overflow.prefill_load[0] = proxy.EngineLoad(p_running, p_waiting, p_kv, at)
        self.overflow.update_decode(0, proxy.EngineLoad(d_running, d_waiting, d_kv, at))

    def hot(self):
        self.load(d_kv=0.96)
        self.load(d_kv=0.96)

    def p_reply(self, request):
        if request.url.path == "/metrics":
            self.metrics_calls["P"] += 1
            return httpx.Response(200, text=METRICS.replace(" 61", " 0").replace(" 3", " 0"))
        payload = json.loads(request.content)
        self.payloads.append(("P", payload))
        if "kv_transfer_params" in payload:
            return httpx.Response(200, json={"kv_transfer_params": {"remote_block_ids": [[123]]}})
        if self.prefill_status != 200:
            return httpx.Response(self.prefill_status, json={"error": {"message": "upstream busy"}})
        if payload.get("stream"):
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                  stream=self.stream or TrackedStream(SSE[:42], SSE[42:-5], SSE[-5:]))
        return httpx.Response(200, json=LOCAL_REPLY)

    def d_reply(self, request):
        if request.url.path == "/metrics":
            self.metrics_calls["D"] += 1
            return httpx.Response(200, text=METRICS)
        self.payloads.append(("D", json.loads(request.content)))
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=SSE)

    @staticmethod
    def request_payload(stream=True):
        return {
            "stream": stream, "model": "GLM-5.3-Flash", "max_tokens": 512,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": IMAGE}},
                {"type": "text", "text": "Color?"}
            ]}],
            "tools": [{"type": "function", "function": {"name": "record"}}],
            "cache_salt": "test-run",
        }

    async def post(self, payload=None, headers=None):
        return await self.client.post("/v1/chat/completions",
                                      json=payload or self.request_payload(), headers=headers)

    async def test_pressure_switches_whole_multimodal_request_with_original_sse(self):
        self.load(d_kv=0.96)
        first = await self.post()
        self.assertEqual(first.headers["x-pd-route"], "pd")
        self.assertEqual([node for node, _ in self.payloads], ["P", "D"])
        self.assertEqual(self.payloads[0][1]["max_tokens"], 1)
        self.assertEqual(self.payloads[1][1]["kv_transfer_params"]["remote_block_ids"], [[123]])
        self.payloads.clear()

        self.load(d_kv=0.96)
        payload = {**self.request_payload(), "kv_transfer_params": {"remote_block_ids": [[99]]}}
        response = await self.post(payload)
        self.assertEqual(response.headers["x-pd-route"], "prefill-local")
        self.assertEqual(response.content, SSE)
        self.assertEqual(self.payloads, [("P", self.request_payload())])
        self.assertEqual(self.overflow.status()["completed"], 1)
        self.assertEqual(self.overflow.status()["local_inflight"], 0)

    async def test_native_json_and_http_error_are_forwarded(self):
        self.hot()
        reply = await self.post(self.request_payload(False))
        self.assertEqual(reply.json(), LOCAL_REPLY)
        self.prefill_status = 429
        failed = await self.post()
        self.assertEqual(failed.status_code, 429)
        self.assertEqual(failed.json()["error"]["message"], "upstream busy")
        self.assertEqual([node for node, _ in self.payloads], ["P", "P"])
        self.assertEqual(self.overflow.status()["completed"], 1)
        self.assertEqual(self.overflow.status()["local_inflight"], 0)

    async def test_affinity_crosses_recovery_and_prefill_queue_overrides_it(self):
        self.hot()
        headers = {"X-PD-Session-Id": "user-01"}
        self.assertEqual((await self.post(headers=headers)).headers["x-pd-route"], "prefill-local")
        self.load(d_kv=0.88)
        self.assertEqual((await self.post()).headers["x-pd-route"], "prefill-local")
        self.load(d_kv=0.84)
        self.assertEqual((await self.post()).headers["x-pd-route"], "pd")
        self.assertEqual((await self.post(headers=headers)).headers["x-pd-route"], "prefill-local")
        self.load(d_kv=0.84, p_waiting=1)
        self.assertEqual((await self.post(headers=headers)).headers["x-pd-route"], "pd")
        self.load(d_kv=0.84)
        self.assertEqual((await self.post(headers=headers)).headers["x-pd-route"], "pd")

    async def test_pending_decode_kv_keeps_normal_handoff(self):
        self.hot()
        proxy.kv_cache.put("conv", {"remote_block_ids": [[4]]})
        response = await self.post({**self.request_payload(), "conversation_id": "conv"})
        self.assertEqual(response.headers["x-pd-route"], "pd")
        self.assertEqual(self.payloads[0][1]["kv_transfer_params"]["remote_block_ids"], [[4]])
        self.assertNotIn("conversation_id", self.payloads[0][1])

    async def test_default_running_trigger_does_not_require_waiting(self):
        self.overflow.config = proxy.OverflowConfig()
        self.load(d_running=60, d_waiting=0, d_kv=0.45)
        self.assertEqual((await self.post()).headers["x-pd-route"], "pd")
        self.load(d_running=60, d_waiting=0, d_kv=0.45)
        self.assertEqual((await self.post()).headers["x-pd-route"], "prefill-local")
        self.load(d_running=59, d_waiting=0, d_kv=0.45)
        self.assertEqual((await self.post()).headers["x-pd-route"], "pd")

    async def test_default_allows_eight_local_requests(self):
        self.overflow.config = proxy.OverflowConfig()
        for _ in range(2):
            self.load(d_running=62, d_waiting=0, p_kv=0.1)
        for _ in range(8):
            self.assertIsNotNone(self.overflow.reserve([self.p], [self.d], ""))
        self.assertIsNone(self.overflow.reserve([self.p], [self.d], ""))
        for _ in range(8):
            self.overflow.release(0, "", True, True)
        self.assertEqual(self.overflow.status()["max_local_per_prefill"], 8)

    async def test_three_producers_admit_up_to_eight_each_and_prioritize_prefill(self):
        self.overflow.config = proxy.OverflowConfig(d_running=40)
        prefills = [SimpleNamespace(id=engine_id) for engine_id in range(3)]
        for _ in range(2):
            self.load(d_running=40)
        for prefill in prefills:
            self.overflow.prefill_load[prefill.id] = proxy.EngineLoad(0, 0, 0.1, time.monotonic())

        self.overflow.prefill_inflight[0] = 1
        for _ in range(16):
            self.assertIsNotNone(self.overflow.reserve(prefills, [self.d], ""))
        self.assertEqual(self.overflow.local_inflight, Counter({1: 8, 2: 8}))
        self.assertIsNone(self.overflow.reserve(prefills, [self.d], ""))

        self.overflow.prefill_inflight[0] = 0
        for _ in range(8):
            self.assertIsNotNone(self.overflow.reserve(prefills, [self.d], ""))
        self.assertEqual(self.overflow.local_inflight, Counter({0: 8, 1: 8, 2: 8}))
        self.assertIsNone(self.overflow.reserve(prefills, [self.d], ""))

    async def test_live_policy_updates_without_revoking_running_requests(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            path.write_text('{"max_local":8,"d_running":60}', encoding="utf-8")
            self.overflow.policy_path = path
            self.overflow.reload_policy()
            self.load(d_kv=0.96)
            self.load(d_kv=0.96)
            for _ in range(2):
                self.assertIsNotNone(self.overflow.reserve([self.p], [self.d], ""))

            path.write_text('{"max_local":1,"d_running":61}', encoding="utf-8")
            self.overflow.reload_policy()
            self.assertEqual(self.overflow.status()["policy_revision"], 3)
            self.assertEqual(self.overflow.status()["local_inflight"], 2)
            self.assertEqual(self.overflow.status()["pressured_decoders"], 0)
            self.load(d_kv=0.96)
            self.load(d_kv=0.96)
            self.assertIsNone(self.overflow.reserve([self.p], [self.d], ""))
            for _ in range(2):
                self.overflow.release(0, "", True, True)

            path.write_text('{"max_local":0}', encoding="utf-8")
            self.overflow.reload_policy()
            self.assertIsNotNone(self.overflow.status()["policy_error"])
            self.assertEqual(self.overflow.status()["max_local_per_prefill"], 1)
            path.write_text(json.dumps({"d_kv_high": 10**400}), encoding="utf-8")
            self.overflow.reload_policy()
            self.assertIsNotNone(self.overflow.status()["policy_error"])
            response = await self.post()
            self.assertEqual(response.headers["x-pd-route"], "prefill-local")
            self.assertEqual(response.headers["x-pd-policy-revision"], "3")

    async def test_queue_pressure_slots_freshness_and_prefill_headroom(self):
        self.load(d_running=64, d_waiting=0)
        self.assertIsNone(self.overflow.reserve([self.p], [self.d], ""))
        for _ in range(2):
            self.load(d_running=60, d_waiting=2)
        self.overflow.prefill_inflight[0] = 1
        self.assertIsNone(self.overflow.reserve([self.p], [self.d], ""))
        self.overflow.prefill_inflight[0] = 0
        self.load(d_running=60, d_waiting=2, p_kv=0.61)
        self.assertIsNone(self.overflow.reserve([self.p], [self.d], ""))
        self.load(d_running=60, d_waiting=2)
        for _ in range(2):
            self.assertIsNotNone(self.overflow.reserve([self.p], [self.d], ""))
        self.assertIsNone(self.overflow.reserve([self.p], [self.d], ""))
        for _ in range(2):
            self.overflow.release(0, "", True, True)
        self.load(d_kv=0.98, age=10)
        self.assertIsNone(self.overflow.reserve([self.p], [self.d], ""))

    async def test_client_disconnect_releases_slot_and_closes_upstream(self):
        self.hot()
        self.assertIsNotNone(self.overflow.reserve([self.p], [self.d], "session"))
        self.stream = TrackedStream(SSE[:40], SSE[40:])
        response = await proxy._serve_locally(
            self.p, "/chat/completions", self.request_payload(), "test", self.overflow, "session", True,
        )

        async def receive():
            await asyncio.Future()

        async def send(message):
            if message["type"] == "http.response.body":
                raise OSError("client disconnected")

        with self.assertRaises(ClientDisconnect):
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
        self.assertTrue(self.stream.closed)
        self.assertEqual(self.overflow.status()["local_inflight"], 0)
        self.assertNotIn("session", self.overflow.affinity)

    async def test_disabled_proxy_uses_existing_path(self):
        proxy.app.state.overflow = None
        reply = await self.post()
        self.assertNotIn("x-pd-route", reply.headers)
        self.assertEqual([node for node, _ in self.payloads], ["P", "D"])
        health = await self.client.get("/health")
        self.assertNotIn("decode_overflow", health.json())

    async def test_poller_queries_real_metrics_path_and_requires_all_roles(self):
        with self.assertRaises(ValueError):
            proxy._parse_engine_load('vllm:num_requests_running 3\n', 1)
        task = asyncio.create_task(self.overflow.poll([self.p], [self.d]))
        try:
            async with asyncio.timeout(4):
                while self.overflow.status()["pressured_decoders"] != 1:
                    await asyncio.sleep(0.01)
            self.assertGreaterEqual(self.metrics_calls["P"], 2)
            self.assertGreaterEqual(self.metrics_calls["D"], 2)
            other_d = SimpleNamespace(id=1)
            self.assertIsNone(self.overflow.reserve([self.p], [self.d, other_d], ""))
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task


if __name__ == "__main__":
    unittest.main(verbosity=2)
