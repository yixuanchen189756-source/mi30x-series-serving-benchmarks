# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Locally modified 2026-12-03: parse SSE records on LF/CRLF to preserve Unicode JSON.
"""Disaggregated Prefill/Decode Proxy with Bidirectional KV Transfer.

This proxy sits between clients and a vLLM Prefill/Decode (P/D) deployment,
routing multi-turn chat requests so that each turn reuses KV cache blocks
from the previous turn's Decode node via bidirectional KV transfer.

Architecture:
    Client  ──►  Proxy  ──►  Prefill (P)  ──►  Decode (D)
                   │              │                 │
                   │   kv_transfer_params flow:     │
                   │   D finish ──► proxy caches    │
                   │   next turn ──► proxy sends    │
                   │   cached D blocks to P ──►     │
                   │   P reads D blocks (bidir)     │
                   │   P sends its blocks to D      │

Per-request flow:
    1. Client sends chat/completions request to proxy.
    2. Proxy looks up cached D block info from the previous turn
       (keyed by conversation_id).
    3. If cache hit, proxy attaches D's block info to the request
       so P can read D's KV blocks instead of recomputing.
    4. Proxy sends request to P (max_tokens=1, non-streaming).
    5. P returns kv_transfer_params with its own block info.
    6. Proxy forwards request + P's block info to D (streaming).
    7. D streams the response. The final chunk includes D's
       kv_transfer_params, which the proxy caches for the next turn.
    8. Proxy returns D's response to the client.

Conversation isolation:
    Each request must include a ``conversation_id`` field (top-level in
    the JSON body) to scope the KV cache across turns. Without it, the
    proxy cannot link turns and falls back to no-cache behavior.

    ``conversation_id`` is a non-standard extension to the OpenAI Chat
    Completions schema, consumed by this proxy and not forwarded to the
    vLLM engine. Strict OpenAI-compatible frontends reject unknown
    fields, so clients must opt in only when targeting this proxy.

Usage:
    python disagg_proxy_multiturn.py \\
        --host 0.0.0.0 --port 8000 \\
        --prefiller-host 10.0.0.1 --prefiller-port 8100 \\
        --decoder-host 10.0.0.2 --decoder-port 8200

Benchmarking:
    Use ``benchmarks/multi_turn/benchmark_serving_multi_turn.py`` with
    the ``--send-conversation-id`` flag to inject a per-conversation
    ``conversation_id`` into every request so this proxy can key
    cross-turn KV cache reuse. The flag is *off by default*: without
    it the benchmark sends OpenAI-schema-compliant payloads and every
    turn lands as a cache MISS in this proxy.

Example:
        python benchmarks/multi_turn/benchmark_serving_multi_turn.py \\
            --model <MODEL> --served-model-name <NAME> \\
            --url http://<proxy_host>:8000 \\
            --input-file generate_multi_turn.json \\
            --num-clients 2 --max-active-conversations 6 \\
            --send-conversation-id

    See ``docs/features/nixl_connector_usage.md`` for the broader
    bidirectional-KV-transfer setup these benchmarks exercise.

    ``--decode-overflow`` lets a prefill engine complete a small number of
    new requests locally when decode is under pressure. The prefill engine
    must also support full generation. Clients can send ``X-PD-Session-Id``
    for short-lived route affinity without requesting NIXL cache handles.

Dependencies:
    pip install fastapi uvicorn httpx

"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import itertools
import json
import logging
import math
import os
import re
import time
import uuid
from collections import Counter, OrderedDict
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import anyio
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

# Logging
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger("disagg_proxy")


# Data structures
@dataclass
class CachedKVEntry:
    """KV transfer parameters cached from D's response for one turn."""

    kv_transfer_params: dict[str, Any]
    timestamp: float = field(default_factory=time.time)


class ConversationKVCache:
    """Per-conversation KV block cache.

    Each conversation is identified by a ``conversation_id`` supplied by
    the client. After D finishes a turn, its ``kv_transfer_params`` are
    stored here. On the next turn, the proxy retrieves them so P can
    read D's blocks via bidirectional KV transfer.
    """

    def __init__(self, ttl_seconds: float = 600.0) -> None:
        self._store: dict[str, CachedKVEntry] = {}
        self._ttl = ttl_seconds

    def get(self, conversation_id: str) -> dict[str, Any] | None:
        """Retrieve and consume cached KV params for a conversation.

        Returns a *copy* of the kv_transfer_params dict, or None.
        The entry is removed after retrieval (single-use).
        """
        entry = self._store.pop(conversation_id, None)
        if entry is None:
            return None
        age = time.time() - entry.timestamp
        if age > self._ttl:
            logger.info(
                "conv=%s: stale cache entry (age=%.1fs > ttl=%.1fs), discarding",
                conversation_id,
                age,
                self._ttl,
            )
            return None
        logger.info(
            "conv=%s: cache HIT (age=%.1fs)",
            conversation_id,
            age,
        )
        return dict(entry.kv_transfer_params)

    def put(self, conversation_id: str, kv_params: dict[str, Any]) -> None:
        """Store D's kv_transfer_params for a conversation."""
        self._store[conversation_id] = CachedKVEntry(
            kv_transfer_params=dict(kv_params),  # defensive copy
        )
        logger.info(
            "conv=%s: cached D blocks (remote_request_id=%s, blocks=%d)",
            conversation_id,
            kv_params.get("remote_request_id", "?"),
            len(kv_params.get("remote_block_ids", [[]])[0])
            if kv_params.get("remote_block_ids")
            else 0,
        )

    def has_pending_transfer(self, conversation_id: str) -> bool:
        entry = self._store.get(conversation_id)
        return entry is not None and time.time() - entry.timestamp <= self._ttl

    def evict_stale(self) -> int:
        """Remove entries older than TTL. Returns count of evicted entries."""
        now = time.time()
        stale = [
            cid
            for cid, entry in self._store.items()
            if now - entry.timestamp > self._ttl
        ]
        for cid in stale:
            del self._store[cid]
        return len(stale)

    @property
    def size(self) -> int:
        return len(self._store)


# Global state
kv_cache = ConversationKVCache(
    ttl_seconds=450.0
)  # Must be < VLLM_NIXL_ABORT_REQUEST_TIMEOUT (480s)


# Service client helpers
@dataclass
class ServiceClient:
    """Wrapper around an httpx.AsyncClient for a P or D instance."""

    client: httpx.AsyncClient
    host: str
    port: int
    id: int


@dataclass(frozen=True)
class EngineLoad:
    running: int
    waiting: int
    kv_usage: float
    sampled_at: float


@dataclass(frozen=True)
class OverflowConfig:
    max_local: int = 8
    d_running: int = 60
    d_waiting: int = 0
    d_kv_high: float = 0.90
    d_kv_low: float = 0.85
    p_kv_limit: float = 0.65
    p_kv_reserve: float = 0.05

    def __post_init__(self) -> None:
        if any(type(n) is not int for n in (self.max_local, self.d_running, self.d_waiting)):
            raise ValueError("Overflow request limits must be integers")
        if min(self.max_local, self.d_running) < 1 or self.d_waiting < 0:
            raise ValueError("Overflow running limits must be positive and the waiting threshold nonnegative")
        fractions = (self.d_kv_low, self.d_kv_high, self.p_kv_limit, self.p_kv_reserve)
        if any(type(n) not in (int, float) for n in fractions):
            raise ValueError("Overflow KV thresholds must be numbers")
        if not 0 <= self.d_kv_low < self.d_kv_high <= 1:
            raise ValueError("Overflow requires 0 <= D KV low < D KV high <= 1")
        if not 0 < self.p_kv_reserve < self.p_kv_limit < 1:
            raise ValueError("Overflow requires 0 < P KV reserve < P KV limit < 1")

    def with_file(self, path: Path) -> OverflowConfig:
        with path.open(encoding="utf-8") as source:
            values = json.load(source)
        if not isinstance(values, dict) or values.keys() - asdict(self).keys():
            raise ValueError("Overflow config must be an object with known policy fields")
        return replace(self, **values)


LOAD_METRIC = re.compile(
    r"^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc)"
    r"(?:\{[^}]*\})?\s+(\S+)"
)


def _parse_engine_load(text: str, sampled_at: float) -> EngineLoad:
    values: dict[str, list[float]] = {}
    for line in text.splitlines():
        match = LOAD_METRIC.match(line)
        if match:
            metric, raw = match.groups()
            values.setdefault(metric, []).append(float(raw))
    if len(values) != 3 or any(not math.isfinite(v) or v < 0 for vs in values.values() for v in vs):
        raise ValueError("Missing or invalid vLLM scheduler metrics")
    running = sum(values["num_requests_running"])
    waiting = sum(values["num_requests_waiting"])
    usage = max(values["kv_cache_usage_perc"])
    if usage > 1 or not running.is_integer() or not waiting.is_integer():
        raise ValueError("Invalid vLLM scheduler metric range")
    return EngineLoad(int(running), int(waiting), usage, sampled_at)


class DecodeOverflow:
    """Admit whole requests to idle P engines using recent scheduler samples."""

    METRICS_MAX_AGE = 3.0
    AFFINITY_TTL = 60.0
    MAX_AFFINITIES = 4096

    def __init__(self, config: OverflowConfig, policy_path: Path | None = None) -> None:
        self.config = config
        self.startup_config = config
        self.policy_path = policy_path
        self.policy_revision = 1
        self.policy_changed_unix_s = time.time()
        self.policy_error: str | None = None
        self.prefill_load: dict[int, EngineLoad] = {}
        self.decode_load: dict[int, EngineLoad] = {}
        self.decode_hot_samples: Counter[int] = Counter()
        self.decode_hot: dict[int, bool] = {}
        self.prefill_inflight: Counter[int] = Counter()
        self.local_inflight: Counter[int] = Counter()
        self.affinity: OrderedDict[str, tuple[int, float]] = OrderedDict()
        self.admitted = 0
        self.completed = 0
        if self.policy_path is not None:
            self.config = self.startup_config.with_file(self.policy_path)

    def reload_policy(self) -> None:
        if self.policy_path is None:
            return
        try:
            updated = self.startup_config.with_file(self.policy_path)
        except (OSError, ValueError) as exc:
            error = str(exc)
            if error != self.policy_error:
                logger.warning("Overflow policy revision %d retained: %s", self.policy_revision, error)
            self.policy_error = error
            return
        self.policy_error = None
        if updated != self.config:
            old_pressure = (self.config.d_running, self.config.d_waiting,
                            self.config.d_kv_high, self.config.d_kv_low)
            new_pressure = (updated.d_running, updated.d_waiting, updated.d_kv_high, updated.d_kv_low)
            if old_pressure != new_pressure:
                self.decode_hot_samples.clear()
                self.decode_hot.clear()
            self.config = updated
            self.policy_revision += 1
            self.policy_changed_unix_s = time.time()
            logger.info("Overflow policy revision %d: %s", self.policy_revision, asdict(updated))

    def update_decode(self, engine_id: int, load: EngineLoad | None) -> None:
        if load is None:
            self.decode_load.pop(engine_id, None)
            self.decode_hot_samples.pop(engine_id, None)
            self.decode_hot.pop(engine_id, None)
            return
        prior = self.decode_load.get(engine_id)
        if prior is None or load.sampled_at - prior.sampled_at > self.METRICS_MAX_AGE:
            self.decode_hot_samples.pop(engine_id, None)
            self.decode_hot.pop(engine_id, None)
        self.decode_load[engine_id] = load
        cfg = self.config
        pressured = load.kv_usage >= cfg.d_kv_high or (
            load.waiting >= cfg.d_waiting and load.running >= cfg.d_running
        )
        if pressured:
            self.decode_hot_samples[engine_id] += 1
            if self.decode_hot_samples[engine_id] >= 2:
                self.decode_hot[engine_id] = True
        else:
            self.decode_hot_samples[engine_id] = 0
            if load.waiting == 0 and load.kv_usage <= cfg.d_kv_low:
                self.decode_hot[engine_id] = False

    async def poll(self, prefills: list[ServiceClient], decodes: list[ServiceClient]) -> None:
        async def sample(engine: ServiceClient, decode: bool) -> None:
            url = f"http://{engine.host}:{engine.port}/metrics"
            try:
                response = await engine.client.get(url, timeout=0.8)
                response.raise_for_status()
                load = _parse_engine_load(response.text, time.monotonic())
            except (httpx.HTTPError, ValueError):
                load = None
            if decode:
                self.update_decode(engine.id, load)
            elif load is None:
                self.prefill_load.pop(engine.id, None)
            else:
                self.prefill_load[engine.id] = load

        while True:
            self.reload_policy()
            await asyncio.gather(
                *(sample(engine, False) for engine in prefills),
                *(sample(engine, True) for engine in decodes),
            )
            await asyncio.sleep(1)

    def _fresh(self, load: EngineLoad | None, now: float) -> bool:
        return load is not None and now - load.sampled_at <= self.METRICS_MAX_AGE

    def reserve(
        self, prefills: list[ServiceClient], decodes: list[ServiceClient], session_key: str
    ) -> tuple[ServiceClient, bool] | None:
        now = time.monotonic()
        if not decodes or not all(self._fresh(self.decode_load.get(d.id), now) for d in decodes):
            return None
        pressured = all(self.decode_hot.get(d.id, False) for d in decodes)
        previous = self.affinity.get(session_key)
        preferred = previous[0] if previous and previous[1] >= now else None
        if not pressured and preferred is None:
            return None

        # The proxy owns these counters on one event loop. There is no await
        # between admission and reservation, including when requests arrive together.
        cfg = self.config
        for p in sorted(prefills, key=lambda p: (p.id != preferred, self.local_inflight[p.id])):
            if not pressured and p.id != preferred:
                continue
            load = self.prefill_load.get(p.id)
            local = self.local_inflight[p.id]
            if (
                load is not None
                and self._fresh(load, now)
                and load.waiting == 0
                and self.prefill_inflight[p.id] == 0
                and load.running <= local
                and local < cfg.max_local
                and load.kv_usage + (local + 1) * cfg.p_kv_reserve <= cfg.p_kv_limit
            ):
                self.local_inflight[p.id] += 1
                self.admitted += 1
                return p, pressured
        return None

    def release(
        self, engine_id: int, session_key: str, pressured: bool, completed: bool
    ) -> None:
        self.local_inflight[engine_id] -= 1
        if completed:
            self.completed += 1
        # An already warm P session may finish its affinity window after D
        # recovers. Only a completion under pressure extends that window.
        if completed and pressured and session_key:
            self.affinity[session_key] = (engine_id, time.monotonic() + self.AFFINITY_TTL)
            self.affinity.move_to_end(session_key)
            if len(self.affinity) > self.MAX_AFFINITIES:
                self.affinity.popitem(last=False)

    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        return {
            "admitted": self.admitted,
            "completed": self.completed,
            "d_running_threshold": self.config.d_running,
            "d_waiting_threshold": self.config.d_waiting,
            "d_kv_high": self.config.d_kv_high,
            "max_local_per_prefill": self.config.max_local,
            "policy_revision": self.policy_revision,
            "policy_changed_unix_s": self.policy_changed_unix_s,
            "policy": asdict(self.config),
            "policy_error": self.policy_error,
            "local_inflight": sum(self.local_inflight.values()),
            "prefill_inflight": sum(self.prefill_inflight.values()),
            "pressured_decoders": sum(
                self.decode_hot.get(i, False) and self._fresh(load, now)
                for i, load in self.decode_load.items()
            ),
        }


def _route_session_key(request: Request, payload: dict[str, Any], conversation_id: str) -> str:
    hint = conversation_id or request.headers.get("x-pd-session-id")
    if not hint:
        return ""
    scope = [request.headers.get("authorization"), payload.get("model"), payload.get("cache_salt"), hint]
    return hashlib.sha256(json.dumps(scope, ensure_ascii=False).encode()).hexdigest()


def _make_headers(request_id: str) -> dict[str, str]:
    """Build HTTP headers for upstream requests."""
    headers = {"X-Request-Id": request_id}
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


async def _send_to_prefill(
    client: ServiceClient,
    endpoint: str,
    req_data: dict[str, Any],
    request_id: str,
) -> dict[str, Any]:
    """Send a non-streaming prefill request (max_tokens=1).

    Returns the JSON response from P, which includes kv_transfer_params.
    """
    payload = req_data.copy()
    payload["stream"] = False
    payload["max_tokens"] = 1
    payload.pop("max_completion_tokens", None)
    payload.pop("min_tokens", None)
    payload.pop("stream_options", None)

    resp = await client.client.post(
        endpoint,
        json=payload,
        headers=_make_headers(request_id),
    )
    resp.raise_for_status()
    return resp.json()


async def _stream_from_decode(
    client: ServiceClient,
    endpoint: str,
    req_data: dict[str, Any],
    request_id: str,
    conversation_id: str,
) -> tuple[str, str | None, dict[str, Any] | None, str, str | None, int | None]:
    """Stream response from D, capturing text and kv_transfer_params.

    Returns (collected_text, finish_reason, kv_params, response_id, created).
    Also stores kv_params in the conversation cache.
    """
    payload = req_data.copy()
    payload["stream"] = True

    collected_text = ""
    finish_reason: str | None = None
    response_id: str | None = None
    model_name: str | None = None
    created: int | None = None
    captured_kv: dict[str, Any] | None = None

    async with client.client.stream(
        "POST",
        endpoint,
        json=payload,
        headers=_make_headers(request_id),
    ) as resp:
        resp.raise_for_status()
        async for line in _iter_vllm_sse_lines(resp):
            if not line or not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                break
            try:
                chunk = json.loads(line[6:])
            except json.JSONDecodeError:
                continue

            if response_id is None:
                response_id = chunk.get("id")
                model_name = chunk.get("model")
                created = chunk.get("created")

            for choice in chunk.get("choices", []):
                collected_text += choice.get("text", "")
                delta = choice.get("delta", {})
                collected_text += delta.get("content", "")
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]

            kv_params = chunk.get("kv_transfer_params")
            if kv_params:
                kv_params["remote_host"] = client.host
                captured_kv = kv_params
                if conversation_id:
                    kv_cache.put(conversation_id, kv_params)

    return (
        collected_text,
        finish_reason,
        captured_kv,
        response_id or request_id,
        model_name,
        created,
    )


async def _iter_vllm_sse_lines(response: httpx.Response):
    # vLLM 以 LF 分隔 SSE 行。JSON 字符串内的 Unicode 行分隔符是正文。
    pending = []
    async for chunk in response.aiter_bytes():
        parts = chunk.split(b"\n")
        if len(parts) == 1:
            pending.append(parts[0])
            continue
        pending.append(parts[0])
        yield b"".join(pending).removesuffix(b"\r").decode("utf-8")
        for line in parts[1:-1]:
            yield line.removesuffix(b"\r").decode("utf-8")
        pending = [parts[-1]]
    if pending and any(pending):
        yield b"".join(pending).decode("utf-8")


async def _stream_from_decode_sse(
    client: ServiceClient,
    endpoint: str,
    req_data: dict[str, Any],
    request_id: str,
    conversation_id: str,
):
    """Yield SSE chunks from D to the client, capturing kv_transfer_params."""
    payload = req_data.copy()
    payload["stream"] = True

    async with client.client.stream(
        "POST",
        endpoint,
        json=payload,
        headers=_make_headers(request_id),
    ) as resp:
        resp.raise_for_status()
        async for line in _iter_vllm_sse_lines(resp):
            if not line:
                yield "\n"
                continue

            if line.startswith("data: ") and line != "data: [DONE]":
                try:
                    chunk = json.loads(line[6:])
                    kv_params = chunk.get("kv_transfer_params")
                    if kv_params and conversation_id:
                        kv_params["remote_host"] = client.host
                        kv_cache.put(conversation_id, kv_params)
                except json.JSONDecodeError:
                    pass

            yield line + "\n"


class _LocalDecodeStream(StreamingResponse):
    def __init__(
        self, upstream: httpx.Response, headers: dict[str, str], release
    ) -> None:
        self.upstream = upstream
        self.release = release
        self.completed = False
        super().__init__(self._chunks(), status_code=upstream.status_code, headers=headers)

    async def _chunks(self):
        partial = b""
        async for chunk in self.upstream.aiter_bytes():
            if not self.completed:
                *lines, partial = (partial + chunk).split(b"\n")
                self.completed = any(line.strip() == b"data: [DONE]" for line in lines)
            yield chunk

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                with anyio.CancelScope(shield=True):
                    await self.upstream.aclose()
            finally:
                self.release(self.completed)


async def _serve_locally(
    prefill: ServiceClient,
    endpoint: str,
    req_data: dict[str, Any],
    request_id: str,
    overflow: DecodeOverflow,
    session_key: str,
    pressured: bool,
    policy_revision: int | None = None,
) -> Response:
    payload = req_data.copy()
    payload.pop("kv_transfer_params", None)
    upstream = None
    handed_off = False
    completed = False
    headers = {"x-pd-route": "prefill-local",
               "x-pd-policy-revision": str(policy_revision or overflow.policy_revision)}

    def release(success: bool) -> None:
        overflow.release(prefill.id, session_key, pressured, success)

    try:
        request = prefill.client.build_request(
            "POST", endpoint, json=payload, headers=_make_headers(request_id)
        )
        upstream = await prefill.client.send(request, stream=bool(payload.get("stream")))
        for key in ("content-type", "cache-control", "retry-after", "x-request-id"):
            if key in upstream.headers:
                headers[key] = upstream.headers[key]
        if (
            payload.get("stream")
            and upstream.is_success
            and "text/event-stream" in upstream.headers.get("content-type", "")
        ):
            response = _LocalDecodeStream(upstream, headers, release)
            handed_off = True
            return response
        body = await upstream.aread()
        completed = upstream.is_success and not payload.get("stream")
        return Response(body, status_code=upstream.status_code, headers=headers)
    except httpx.RequestError as exc:
        logger.warning("[%s] Local generation on P failed: %s", request_id, type(exc).__name__)
        return JSONResponse(
            {"error": {"message": "Local generation upstream unavailable", "type": "server_error"}},
            status_code=504 if isinstance(exc, httpx.TimeoutException) else 502,
            headers=headers,
        )
    finally:
        if not handed_off:
            try:
                if upstream is not None:
                    with anyio.CancelScope(shield=True):
                        await upstream.aclose()
            finally:
                release(completed)


# FastAPI application
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize HTTP clients for P and D instances."""
    app.state.prefill_clients: list[ServiceClient] = []
    app.state.decode_clients: list[ServiceClient] = []

    for i, (host, port) in enumerate(global_args.prefiller_instances):
        app.state.prefill_clients.append(
            ServiceClient(
                client=httpx.AsyncClient(
                    timeout=None,
                    base_url=f"http://{host}:{port}/v1",
                ),
                host=host,
                port=port,
                id=i,
            )
        )

    for i, (host, port) in enumerate(global_args.decoder_instances):
        app.state.decode_clients.append(
            ServiceClient(
                client=httpx.AsyncClient(
                    timeout=None,
                    base_url=f"http://{host}:{port}/v1",
                ),
                host=host,
                port=port,
                id=i,
            )
        )

    app.state.prefill_iter = itertools.cycle(range(len(app.state.prefill_clients)))
    app.state.decode_iter = itertools.cycle(range(len(app.state.decode_clients)))
    config = global_args.overflow_config
    overflow = DecodeOverflow(config, global_args.overflow_config_file) if config is not None else None
    app.state.overflow = overflow
    poll = None
    if overflow is not None:
        poll = asyncio.create_task(overflow.poll(app.state.prefill_clients, app.state.decode_clients))

    logger.info(
        "Ready: %d prefill, %d decode instances",
        len(app.state.prefill_clients),
        len(app.state.decode_clients),
    )
    try:
        yield
    finally:
        if poll is not None:
            poll.cancel()
            with suppress(asyncio.CancelledError):
                await poll
        for sc in app.state.prefill_clients + app.state.decode_clients:
            await sc.client.aclose()


app = FastAPI(title="Disaggregated P/D Proxy (Multi-turn)", lifespan=lifespan)


def _next_client(app_state, role: str) -> ServiceClient:
    if role == "prefill":
        return app_state.prefill_clients[next(app_state.prefill_iter)]
    return app_state.decode_clients[next(app_state.decode_iter)]


# Request handler
async def _handle_request(api_path: str, request: Request):
    """Core request handler for both /v1/chat/completions and /v1/completions."""
    req_data = await request.json()
    request_id = str(uuid.uuid4())
    conversation_id: str = req_data.pop("conversation_id", "")
    client_wants_stream = req_data.get("stream", False)
    state = request.app.state
    overflow = getattr(state, "overflow", None)
    route_headers = None
    if overflow is not None:
        policy_revision = overflow.policy_revision
        session_key = _route_session_key(request, req_data, conversation_id)
        if not conversation_id or not kv_cache.has_pending_transfer(conversation_id):
            local = overflow.reserve(state.prefill_clients, state.decode_clients, session_key)
            if local is not None:
                prefill_client, pressured = local
                return await _serve_locally(
                    prefill_client, api_path, req_data, request_id, overflow, session_key, pressured,
                    policy_revision,
                )
        overflow.affinity.pop(session_key, None)
        route_headers = {"x-pd-route": "pd", "x-pd-policy-revision": str(policy_revision)}

    if not conversation_id:
        logger.warning(
            "[%s] No conversation_id provided — KV cache reuse disabled "
            "for this request. Add a 'conversation_id' field to enable "
            "cross-turn KV sharing. When using "
            "benchmarks/multi_turn/benchmark_serving_multi_turn.py, pass "
            "--send-conversation-id (off by default).",
            request_id,
        )

    # Step 1: Look up cached D blocks from the previous turn
    cached_kv = kv_cache.get(conversation_id) if conversation_id else None

    if cached_kv:
        # Tell P to read D's blocks (bidirectional transfer)
        cached_kv["do_remote_decode"] = True
        cached_kv["do_remote_prefill"] = False
        req_data["kv_transfer_params"] = cached_kv
        logger.info(
            "[%s] conv=%s: sending D's cached blocks to P (remote_request_id=%s)",
            request_id,
            conversation_id,
            cached_kv.get("remote_request_id"),
        )
    else:
        # No cached blocks — P recomputes from scratch
        req_data["kv_transfer_params"] = {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "remote_engine_id": None,
            "remote_block_ids": None,
            "remote_host": None,
            "remote_port": None,
        }
        logger.info("[%s] conv=%s: cache MISS", request_id, conversation_id)

    # Step 2: Send to Prefill node (non-streaming, max_tokens=1)
    prefill_client = _next_client(state, "prefill")
    t0 = time.time()
    if overflow is not None:
        overflow.prefill_inflight[prefill_client.id] += 1
    try:
        prefill_resp = await _send_to_prefill(prefill_client, api_path, req_data, request_id)
    finally:
        if overflow is not None:
            overflow.prefill_inflight[prefill_client.id] -= 1
    logger.info(
        "[%s] Prefill done in %.0fms",
        request_id,
        (time.time() - t0) * 1000,
    )

    # Attach P's kv_transfer_params for D to read P's blocks
    p_kv_params = prefill_resp.get("kv_transfer_params", {})
    if p_kv_params:
        p_kv_params["remote_host"] = prefill_client.host
        req_data["kv_transfer_params"] = p_kv_params

    # Step 3: Stream from Decode node, capturing kv_transfer_params
    decode_client = _next_client(state, "decode")

    if client_wants_stream:
        return StreamingResponse(
            _stream_from_decode_sse(
                decode_client,
                api_path,
                req_data,
                request_id,
                conversation_id,
            ),
            media_type="text/event-stream",
            headers=route_headers,
        )

    text, finish_reason, _, resp_id, model, created = await _stream_from_decode(
        decode_client,
        api_path,
        req_data,
        request_id,
        conversation_id,
    )

    # Build OpenAI-compatible response
    is_chat = "messages" in req_data
    if is_chat:
        body = {
            "id": resp_id,
            "object": "chat.completion",
            "created": created or int(time.time()),
            "model": model or req_data.get("model", ""),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": None,
        }
    else:
        body = {
            "id": resp_id,
            "object": "text_completion",
            "created": created or int(time.time()),
            "model": model or req_data.get("model", ""),
            "choices": [
                {
                    "index": 0,
                    "text": text,
                    "logprobs": None,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": None,
        }
    return JSONResponse(content=body, headers=route_headers)


# Routes
@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    return await _handle_request("/chat/completions", request)


@app.post("/v1/completions")
async def completions(request: Request):
    return await _handle_request("/completions", request)


@app.get("/health")
async def health(request: Request):
    evicted = kv_cache.evict_stale()
    status = {
        "status": "ok",
        "cached_conversations": kv_cache.size,
        "evicted_stale": evicted,
    }
    overflow = getattr(request.app.state, "overflow", None)
    if overflow is not None:
        status["decode_overflow"] = overflow.status()
    return status


# CLI
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Disaggregated P/D proxy with bidirectional KV transfer",
    )
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--prefiller-host",
        "--prefiller-hosts",
        dest="prefiller_hosts",
        nargs="+",
        default=["localhost"],
    )
    p.add_argument(
        "--prefiller-port",
        "--prefiller-ports",
        dest="prefiller_ports",
        type=int,
        nargs="+",
        default=[8100],
    )
    p.add_argument(
        "--decoder-host",
        "--decoder-hosts",
        dest="decoder_hosts",
        nargs="+",
        default=["localhost"],
    )
    p.add_argument(
        "--decoder-port",
        "--decoder-ports",
        dest="decoder_ports",
        type=int,
        nargs="+",
        default=[8200],
    )
    p.add_argument("--decode-overflow", action="store_true",
                   help="Allow an idle P engine to complete new requests under D pressure")
    p.add_argument("--overflow-max-local", type=int, default=8)
    p.add_argument("--overflow-d-running", type=int, default=60)
    p.add_argument("--overflow-d-waiting", type=int, default=0,
                   help="Optional D wait-queue requirement for the running-request trigger")
    p.add_argument("--overflow-d-kv-high", type=float, default=0.90)
    p.add_argument("--overflow-d-kv-low", type=float, default=0.85)
    p.add_argument("--overflow-p-kv-limit", type=float, default=0.65)
    p.add_argument("--overflow-p-kv-reserve", type=float, default=0.05,
                   help="Conservative fraction of P's KV pool reserved per local request")
    p.add_argument("--overflow-config-file", type=Path,
                   help="Optional JSON policy read before each scheduler metrics poll")
    args = p.parse_args()

    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        p.error("Number of prefiller hosts must match ports")
    if len(args.decoder_hosts) != len(args.decoder_ports):
        p.error("Number of decoder hosts must match ports")

    args.overflow_config = None
    if args.overflow_config_file is not None and not args.decode_overflow:
        p.error("--overflow-config-file requires --decode-overflow")
    if args.decode_overflow:
        try:
            args.overflow_config = OverflowConfig(
                args.overflow_max_local, args.overflow_d_running, args.overflow_d_waiting,
                args.overflow_d_kv_high, args.overflow_d_kv_low, args.overflow_p_kv_limit,
                args.overflow_p_kv_reserve,
            )
            if args.overflow_config_file is not None:
                args.overflow_config.with_file(args.overflow_config_file)
        except (OSError, ValueError) as exc:
            p.error(str(exc))
    args.prefiller_instances = list(zip(args.prefiller_hosts, args.prefiller_ports))
    args.decoder_instances = list(zip(args.decoder_hosts, args.decoder_ports))
    return args


if __name__ == "__main__":
    global global_args
    global_args = parse_args()

    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
