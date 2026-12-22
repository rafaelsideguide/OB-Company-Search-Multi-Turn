"""Minimal client for the hosted Firecrawl MCP server (streamable HTTP, JSON-RPC 2.0).

The "fullstack" Firecrawl setup hands the agent a set of MCP tools instead of one web_search function:
web search, B2B people/company waterfalls, page scrape (when allowed), and the Alexandria data library
(catalogue browsing and typed provider reads). The agent picks which tool to call; the harness enforces its
own search budget and prices each call from exact reported credits.

Transport reuses `harness.tool_api.session_for` and `connect_ms()` so persistent connections stay pooled
across threads and DNS/TCP/TLS setup is excluded from tool latency just like every REST adapter. Immutable
`tools/list` specs and server `instructions` are cached per run and refreshed automatically if the MCP
session expires.
"""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import tool_api

DEFAULT_URL = "https://mcp.firecrawl.dev/v2/mcp"
# The recommended tool set: the agent searches the web, reads pages, searches/enriches B2B people & companies
# via Alexandria's waterfalls, and explores/runs catalogued Alexandria providers when a provider covers the task.
DEFAULT_TOOLS = (
    "firecrawl_search",
    "firecrawl_scrape",
    "people_company_search",
    "people_company_enrich",
    "alexandria_library_search",
    "alexandria_library_read",
)
# Catalogue browsing returns contracts, not data, and is free; it is not charged against the search budget.
FREE_TOOLS = ("alexandria_library_search",)
FETCH_TOOLS = ("firecrawl_scrape",)
PROTOCOL_VERSION = "2025-03-26"
MAX_TOOL_DESCRIPTION = 1024  # OpenAI function-tool description limit

# List defaults apply ONLY to fixed-price or free tools. Variable paid tools (alexandria_library_read,
# people_company_search, people_company_enrich) never silently fall back to 0.0 credits when omitted.
_MCP_FIXED_FALLBACK_CREDITS: dict[str, float] = {
    "firecrawl_search": 2.0,
    "firecrawl_scrape": 1.0,
    "alexandria_library_search": 0.0,
}
_MCP_VARIABLE_PAID_TOOLS = frozenset({
    "people_company_search",
    "people_company_enrich",
    "alexandria_library_read",
})
_MCP_CREDIT_KEYS = ("creditsCost", "creditsUsed", "credits_used", "credits")

# Per-run thread-safe cache of (session_id, instructions, tool specs) keyed by (url, api_key, tools, req_fn_id).
_SPEC_CACHE: dict[tuple[str, str, tuple[str, ...], int | None], tuple[str | None, str, list[dict[str, Any]]]] = {}
_SPEC_CACHE_GUARD = threading.Lock()
_SPEC_KEY_LOCKS: dict[tuple[str, str, tuple[str, ...], int | None], threading.Lock] = {}


def clear_spec_cache() -> None:
    """Clear cached MCP session metadata and tool specs (useful in tests)."""
    with _SPEC_CACHE_GUARD:
        _SPEC_CACHE.clear()
        _SPEC_KEY_LOCKS.clear()


def _lock_for(key: tuple[str, str, tuple[str, ...], int | None]) -> threading.Lock:
    with _SPEC_CACHE_GUARD:
        lock = _SPEC_KEY_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _SPEC_KEY_LOCKS[key] = lock
        return lock


class McpConnectionError(RuntimeError):
    """Raised when the MCP session cannot initialize or list the configured tools."""

    def __init__(self, message: str, *, http_status: int = 0):
        super().__init__(message)
        self.http_status = http_status


def _normalize_description(spec: dict[str, Any]) -> str:
    return " ".join((spec.get("description") or "").split())


def _split_description(description: str) -> tuple[str, str]:
    """Keep the function-tool description within OpenAI's 1,024-char limit without losing its tail."""
    if len(description) <= MAX_TOOL_DESCRIPTION:
        return description, ""
    head = description[: MAX_TOOL_DESCRIPTION - 1]
    cut = head.rsplit(" ", 1)[0] if " " in head else head
    tail = description[len(cut):].lstrip()
    return cut + "…", tail


def _sanitize_parameters(
    tool_name: str,
    input_schema: dict[str, Any] | None,
    *,
    max_results: int | None = None,
) -> dict[str, Any]:
    """Prepare an MCP inputSchema for OpenAI function tools.

    Strips `$schema` and removes `scrapeOptions` from `firecrawl_search` so `search_only` never scrapes pages
    and `search_and_fetch` routes every page fetch through `firecrawl_scrape` under `max_fetches`.
    Also caps `firecrawl_search.limit` when `max_results` is supplied.
    """
    parameters = copy.deepcopy(input_schema or {"type": "object", "properties": {}})
    parameters.pop("$schema", None)
    if tool_name == "firecrawl_search":
        props = parameters.get("properties")
        if isinstance(props, dict):
            props.pop("scrapeOptions", None)
            if max_results is not None and isinstance(props.get("limit"), dict):
                existing_max = props["limit"].get("maximum")
                if isinstance(existing_max, (int, float)) and not isinstance(existing_max, bool):
                    props["limit"]["maximum"] = min(int(existing_max), max_results)
                else:
                    props["limit"]["maximum"] = max_results
        req = parameters.get("required")
        if isinstance(req, list) and "scrapeOptions" in req:
            parameters["required"] = [field for field in req if field != "scrapeOptions"]
    return parameters


def sanitize_call_arguments(
    name: str,
    arguments: dict[str, Any],
    *,
    allow_fetch: bool = False,
    max_results: int | None = None,
) -> dict[str, Any]:
    """Normalize tool arguments before executing an MCP call.

    - Drops `scrapeOptions` on `firecrawl_search` so `search_only` never scrapes pages (and even with
      `allow_fetch=True`, page fetches must use `firecrawl_scrape`).
    - Injects default `limit = max_results` when omitted on `firecrawl_search` and clamps `1 <= limit <= max_results`.
    """
    clean = dict(arguments)
    if name == "firecrawl_search":
        clean.pop("scrapeOptions", None)
        if max_results is not None:
            raw_limit = clean.get("limit")
            if raw_limit is None or isinstance(raw_limit, bool):
                clean["limit"] = max_results
            else:
                try:
                    limit_int = int(raw_limit)
                except (TypeError, ValueError):
                    limit_int = max_results
                clean["limit"] = max(1, min(limit_int, max_results))
    return clean


def _parse_sse_or_json(raw: str) -> list[dict[str, Any]]:
    """Parse SSE `data:` events or a plain JSON-RPC body.

    Splits strictly on `\n` after `\r\n`/`\r` normalization (never `.splitlines()`, which breaks on Unicode
    `U+2028`/`U+2029` inside JSON strings) and skips non-JSON keepalives/sentinels like `data: [DONE]`.
    """
    messages: list[dict[str, Any]] = []
    for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload:
            continue
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            messages.append(parsed)
        elif isinstance(parsed, list):
            messages.extend(item for item in parsed if isinstance(item, dict))
    if not messages and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, dict):
            messages = [parsed]
        elif isinstance(parsed, list):
            messages = [item for item in parsed if isinstance(item, dict)]
    return messages


def _is_session_expired(status: int, reply: dict[str, Any]) -> bool:
    if status == 404:
        return True
    msg = str((reply.get("error") or {}).get("message") or "").lower()
    if status in (400, 404) and "session" in msg:
        return True
    if "session" in msg and any(
        tok in msg for tok in ("expired", "not found", "invalid", "unknown", "missing", "terminated")
    ):
        return True
    return False


def _positive_num(val: Any) -> float | None:
    if not isinstance(val, bool) and isinstance(val, (int, float)) and val >= 0:
        return float(val)
    return None


def _sum_list_credits(items: Any) -> float | None:
    if not isinstance(items, list):
        return None
    total = 0.0
    found = False
    for item in items:
        if not isinstance(item, dict):
            continue
        item_meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else None
        for src in (item, item_meta):
            if not isinstance(src, dict):
                continue
            matched = False
            for key in _MCP_CREDIT_KEYS:
                num = _positive_num(src.get(key))
                if num is not None:
                    total += num
                    found = True
                    matched = True
                    break
            if matched:
                break
    return total if found else None


def _extract_credits_from_obj(parsed: Any) -> float | None:
    """Extract reported Firecrawl credits from root, data, metadata, data.metadata, structuredContent,
    data.alexandria[], providers[], or batched results[]."""
    if not isinstance(parsed, dict):
        return None
    data = parsed.get("data") if isinstance(parsed.get("data"), dict) else None
    metadata = parsed.get("metadata") if isinstance(parsed.get("metadata"), dict) else None
    data_meta = data.get("metadata") if isinstance(data, dict) and isinstance(data.get("metadata"), dict) else None
    for container in (parsed, data, metadata, data_meta):
        if not isinstance(container, dict):
            continue
        for key in _MCP_CREDIT_KEYS:
            num = _positive_num(container.get(key))
            if num is not None:
                return num
    if isinstance(parsed.get("structuredContent"), dict):
        found = _extract_credits_from_obj(parsed["structuredContent"])
        if found is not None:
            return found
    for list_val in (
        data.get("alexandria") if isinstance(data, dict) else None,
        parsed.get("providers"),
        data.get("providers") if isinstance(data, dict) else None,
        parsed.get("results"),
        data.get("results") if isinstance(data, dict) else None,
    ):
        total = _sum_list_credits(list_val)
        if total is not None:
            return total
    return None


def extract_mcp_credits(
    text: str,
    tool_name: str,
    raw: Any = None,
    *,
    arguments: dict[str, Any] | None = None,
) -> float | None:
    """Read exact Firecrawl credits reported in an MCP tool reply.

    Falls back to list defaults only for fixed-price/free tools (`firecrawl_search`, `firecrawl_scrape`,
    `alexandria_library_search`). Paid variable tools (`alexandria_library_read`, `people_company_search`,
    `people_company_enrich`) return `None` when credits are omitted so they are never silently billed `$0.0`.
    """
    candidates: list[Any] = []
    try:
        candidates.append(json.loads(text))
    except (TypeError, json.JSONDecodeError):
        pass
    if isinstance(raw, dict):
        if isinstance(raw.get("structuredContent"), dict):
            candidates.append(raw["structuredContent"])
        candidates.append(raw)
    for parsed in candidates:
        found = _extract_credits_from_obj(parsed)
        if found is not None:
            return found
    if tool_name == "firecrawl_search":
        raw_limit = (arguments or {}).get("limit")
        if isinstance(raw_limit, (int, float)) and not isinstance(raw_limit, bool) and raw_limit > 0:
            return 2.0 * max(1, (int(raw_limit) + 9) // 10)
        return _MCP_FIXED_FALLBACK_CREDITS["firecrawl_search"]
    if tool_name in _MCP_FIXED_FALLBACK_CREDITS:
        return _MCP_FIXED_FALLBACK_CREDITS[tool_name]
    return None


@dataclass
class McpCall:
    name: str
    arguments: dict[str, Any]
    text: str
    is_error: bool
    http_status: int
    elapsed_ms: int
    error: str | None = None
    raw: Any = None
    attempts: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class FirecrawlMcp:
    api_key: str
    url: str = DEFAULT_URL
    tools: tuple[str, ...] = DEFAULT_TOOLS
    timeout: float = 120.0
    retries: int = 3
    session_id: str | None = None
    # The server's own guidance for the model, from the initialize reply. The MCP spec says a client may add it to
    # its system prompt; it is what tells the agent when to look for a data provider before scraping.
    instructions: str = ""
    request_fn: Callable[..., Any] | None = None
    sleep_fn: Callable[[float], None] = time.sleep
    use_cache: bool = True
    _specs: list[dict[str, Any]] = field(default_factory=list)
    _next_id: int = 0

    @classmethod
    def from_env(cls, tools: tuple[str, ...] | list[str] | None = None, **kwargs: Any) -> "FirecrawlMcp":
        key = (os.environ.get("FIRECRAWL_API_KEY") or "").strip()
        if not key:
            raise RuntimeError("FIRECRAWL_API_KEY is not set")
        url = (os.environ.get("FIRECRAWL_MCP_URL") or DEFAULT_URL).strip()
        return cls(api_key=key, url=url, tools=tuple(tools or DEFAULT_TOOLS), **kwargs)

    def _cache_key(self) -> tuple[str, str, tuple[str, ...], int | None]:
        return (self.url, self.api_key, self.tools, id(self.request_fn) if self.request_fn is not None else None)

    def _invalidate_cache(self) -> None:
        if not self.use_cache:
            return
        with _SPEC_CACHE_GUARD:
            _SPEC_CACHE.pop(self._cache_key(), None)

    # ---- transport -------------------------------------------------------------------------------------------
    def _post_once(self, body: dict[str, Any]) -> tuple[int, list[dict[str, Any]], int, str | None]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self.api_key}",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        req_fn = self.request_fn or tool_api.session_for(self.url).request
        connect_before = tool_api.connect_ms()
        started = time.perf_counter()
        try:
            resp = req_fn(method="POST", url=self.url, headers=headers, json=body, timeout=self.timeout)
            latency_ms = max(0, round((time.perf_counter() - started) * 1000 - (tool_api.connect_ms() - connect_before)))
            status = int(resp.status_code)
            resp_headers = getattr(resp, "headers", None)
            sid = resp_headers.get("Mcp-Session-Id") if resp_headers else None
            if sid:
                self.session_id = sid
            raw = str(getattr(resp, "text", "") or "")
        except Exception as exc:  # noqa: BLE001
            latency_ms = max(0, round((time.perf_counter() - started) * 1000 - (tool_api.connect_ms() - connect_before)))
            return 0, [], latency_ms, f"{type(exc).__name__}: {exc}"

        if status >= 400:
            return status, [{"error": {"message": raw[:800]}}], latency_ms, None

        messages = _parse_sse_or_json(raw)
        if not messages and raw.strip():
            return status, [{"error": {"message": raw[:800]}}], latency_ms, None
        return status, messages, latency_ms, None

    def _post(self, body: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
        status, messages, _latency_ms, net_err = self._post_once(body)
        if net_err is not None:
            return 0, [{"error": {"message": net_err}}]
        return status, messages

    def _rpc(
        self, method: str, params: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any], int, list[dict[str, Any]]]:
        self._next_id += 1
        req_id = self._next_id
        body = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
        attempts: list[dict[str, Any]] = []
        last_status = 0
        last_reply: dict[str, Any] = {"error": {"message": "no JSON-RPC reply"}}
        last_latency = 0

        for attempt in range(1, self.retries + 2):
            sent_at = time.time()
            status, messages, latency_ms, net_err = self._post_once(body)
            last_status, last_latency = status, latency_ms
            if net_err is not None:
                last_reply = {"error": {"message": net_err}}
                attempts.append({
                    "attempt": attempt,
                    "status_code": None,
                    "latency_ms": latency_ms,
                    "sent_at": sent_at,
                    "error": net_err,
                })
                if attempt > self.retries:
                    break
                backoff_s = min(2 ** (attempt - 1), 8)
                attempts[-1]["backoff_ms"] = backoff_s * 1000
                self.sleep_fn(backoff_s)
                continue

            reply = None
            for message in messages:
                if message.get("id") == req_id or "result" in message or "error" in message:
                    reply = message
                    break
            last_reply = reply if reply is not None else {"error": {"message": "no JSON-RPC reply"}}
            attempts.append({
                "attempt": attempt,
                "status_code": status,
                "latency_ms": latency_ms,
                "sent_at": sent_at,
            })
            if status in tool_api.RETRYABLE_STATUS and attempt <= self.retries:
                backoff_s = min(2 ** (attempt - 1), 8)
                attempts[-1]["backoff_ms"] = backoff_s * 1000
                self.sleep_fn(backoff_s)
                continue
            break

        return last_status, last_reply, last_latency, attempts

    def _handshake(self) -> None:
        self.session_id = None
        status, reply, _latency, _attempts = self._rpc("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "openbenchmarks-harness", "version": "1"},
        })
        if "result" not in reply:
            raise McpConnectionError(
                f"MCP initialize failed (HTTP {status}): {reply.get('error')}",
                http_status=status,
            )
        self.instructions = str(reply["result"].get("instructions") or "")
        self._post_once({"jsonrpc": "2.0", "method": "notifications/initialized"})
        status, reply, _latency, _attempts = self._rpc("tools/list")
        if "result" not in reply:
            raise McpConnectionError(
                f"MCP tools/list failed (HTTP {status}): {reply.get('error')}",
                http_status=status,
            )
        listed = {
            tool["name"]: tool
            for tool in reply["result"].get("tools", [])
            if isinstance(tool, dict) and tool.get("name")
        }
        missing = [name for name in self.tools if name not in listed]
        if missing:
            # Firecrawl MCP serves a keyless tool list (missing Alexandria / company tools) on HTTP 200 when a
            # key is invalid or lacks access. Mark that as HTTP 401 so callers classify it as an account error.
            auth_missing = any(
                name.startswith(("alexandria_", "people_company_")) for name in missing
            )
            effective_status = 401 if auth_missing and status < 400 else status
            raise McpConnectionError(
                f"MCP server does not list {missing}; listed: {sorted(listed)}",
                http_status=effective_status,
            )
        self._specs = [listed[name] for name in self.tools]

    def connect(self, *, force: bool = False) -> None:
        if not force and self._specs:
            return
        if not self.use_cache:
            self._handshake()
            return
        key = self._cache_key()
        with _lock_for(key):
            if not force:
                cached = _SPEC_CACHE.get(key)
                if cached is not None:
                    self.session_id, self.instructions, cached_specs = cached
                    self._specs = copy.deepcopy(cached_specs)
                    return
            self._handshake()
            _SPEC_CACHE[key] = (self.session_id, self.instructions, copy.deepcopy(self._specs))

    # ---- what the model sees ---------------------------------------------------------------------------------
    def tool_specs(self, *, allow_fetch: bool = True, max_results: int | None = None) -> list[dict[str, Any]]:
        """OpenAI Responses function tools built from the server's own tool names, descriptions and input schemas."""
        self.connect()
        out = []
        for spec in self._specs:
            if spec["name"] in FETCH_TOOLS and not allow_fetch:
                continue
            description, _ = _split_description(_normalize_description(spec))
            parameters = _sanitize_parameters(spec["name"], spec.get("inputSchema"), max_results=max_results)
            out.append({
                "type": "function",
                "name": spec["name"],
                "description": description,
                "parameters": parameters,
                "strict": False,
            })
        return out

    def system_instructions(self, *, allow_fetch: bool = True) -> str:
        """The server's instructions for the model, added after the harness's own system prompt, as an MCP client
        would, plus any server tool-description text clipped by OpenAI's 1,024-char tool-description limit.
        FIRECRAWL_MCP_INSTRUCTIONS=0 leaves them out (an ablation knob, not a setup)."""
        self.connect()
        if os.environ.get("FIRECRAWL_MCP_INSTRUCTIONS") == "0":
            return ""
        parts = [self.instructions] if self.instructions else []
        overflow: list[str] = []
        for spec in self._specs:
            if spec["name"] in FETCH_TOOLS and not allow_fetch:
                continue
            _, tail = _split_description(_normalize_description(spec))
            if tail:
                overflow.append(f"- {spec['name']} (continued): {tail}")
        if overflow:
            parts.append("Additional MCP tool descriptions:\n" + "\n".join(overflow))
        return "\n\n".join(parts)

    def is_free(self, name: str) -> bool:
        return name in FREE_TOOLS

    def is_fetch(self, name: str) -> bool:
        return name in FETCH_TOOLS

    # ---- calls -----------------------------------------------------------------------------------------------
    def call(self, name: str, arguments: dict[str, Any]) -> McpCall:
        self.connect()
        if name not in self.tools:
            return McpCall(name, arguments, "", True, 0, 0, error=f"unknown tool {name}")
        clean_args = sanitize_call_arguments(name, arguments)
        had_session = bool(self.session_id)
        status, reply, elapsed_ms, attempts = self._rpc("tools/call", {"name": name, "arguments": clean_args})
        if "result" not in reply and had_session and _is_session_expired(status, reply):
            self._invalidate_cache()
            self._specs = []
            self.session_id = None
            self.connect(force=True)
            status, reply, elapsed_ms, retry_attempts = self._rpc("tools/call", {"name": name, "arguments": clean_args})
            offset = len(attempts)
            for item in retry_attempts:
                merged = dict(item)
                merged["attempt"] = offset + int(item.get("attempt", 1))
                attempts.append(merged)
        if "result" not in reply:
            message = (reply.get("error") or {}).get("message") or str(reply)[:800]
            return McpCall(
                name, clean_args, "", True, status, elapsed_ms,
                error=f"MCP error (HTTP {status}): {message}", attempts=attempts,
            )
        result = reply["result"]
        parts = [c.get("text", "") for c in result.get("content", []) if isinstance(c, dict) and c.get("type") == "text"]
        text = "\n".join(part for part in parts if part)
        if not text and result.get("structuredContent") is not None:
            text = json.dumps(result["structuredContent"], ensure_ascii=False)
        is_error = bool(result.get("isError"))
        return McpCall(
            name, clean_args, text, is_error, status, elapsed_ms,
            error=text[:800] if is_error else None, raw=result, attempts=attempts,
        )


def urls_in(text: str) -> list[str]:
    """Deduplicated http(s) URLs found in a tool reply, in order of appearance."""
    return list(dict.fromkeys(m.rstrip(').,"\'>]') for m in re.findall(r"https?://[^\s\"'<>)\]]+", text or "")))
