"""Firecrawl: web search, and scrape as the page fetch.

A setup with `request_config.mcp` goes through the hosted Firecrawl MCP server instead: the agent gets the
server's own tools (web search, scrape, Alexandria library search and read) and picks which to call, while the
plain `search` and `fetch` below still work for warm-ups and search replay by calling the same two MCP tools.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any

from .. import tool_api
from ..firecrawl_mcp import FETCH_TOOLS, FREE_TOOLS, FirecrawlMcp, McpCall
from ..tool_api import VendorCall, VendorSpec, hit, page

_CLIENTS: dict[str, FirecrawlMcp] = {}
_CLIENTS_LOCK = threading.Lock()


def _client(spec: VendorSpec) -> FirecrawlMcp:
    """One connected client per setup, so initialize and tools/list run once per process."""
    with _CLIENTS_LOCK:
        client = _CLIENTS.get(spec.key)
        if client is None:
            client = FirecrawlMcp.from_env(tools=spec.request_config.get("tools"))
            client.connect()
            _CLIENTS[spec.key] = client
    return client


def _json(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return {"_raw": text}


def mcp_tools(spec: VendorSpec, allow_fetch: bool) -> list[dict[str, Any]]:
    return _client(spec).tool_specs(allow_fetch=allow_fetch)


def mcp_instructions(spec: VendorSpec) -> str:
    return _client(spec).system_instructions()


def _mcp_call(spec: VendorSpec, name: str, arguments: dict[str, Any]) -> VendorCall:
    """One MCP tool call as a vendor call; the reply text is the raw response."""
    reply: McpCall = _client(spec).call(name, arguments)
    unit_cost = 0.0 if name in FREE_TOOLS else spec.fetch_unit_cost_usd if name in FETCH_TOOLS else spec.search_unit_cost_usd
    return VendorCall(
        status="error" if reply.is_error else "ok", latency_ms=reply.elapsed_ms,
        raw_request={"tool": name, "arguments": arguments}, raw_response=reply.text, error=reply.error,
        attempts=[{"attempt": 1, "status_code": reply.http_status, "latency_ms": reply.elapsed_ms}],
        cost_usd=0.0 if reply.is_error else unit_cost, hits=[],
    )


def call_tool(spec: VendorSpec, name: str, arguments: dict[str, Any], max_chars: int) -> VendorCall:
    """An agent-picked MCP tool call; a scrape also reads the page, like `fetch` does."""
    call = _mcp_call(spec, name, arguments)
    if call.status == "ok" and name in FETCH_TOOLS:
        try:
            call.page = read_page(spec, str(arguments.get("url") or ""), _json(call.raw_response), max_chars)
        except Exception as exc:  # noqa: BLE001
            call.status, call.error, call.cost_usd = "error", f"{type(exc).__name__}: {exc}", 0.0
    return call


def search(spec: VendorSpec, query: str, max_results: int) -> VendorCall:
    if spec.request_config.get("mcp"):
        call = _mcp_call(spec, "firecrawl_search", {"query": query, "limit": max_results, "objective": query})
        call.raw_response = _json(call.raw_response)
        return call
    return tool_api.request(
        method="POST", url="https://api.firecrawl.dev/v2/search",
        headers={"Authorization": f"Bearer {os.environ['FIRECRAWL_API_KEY']}", "Content-Type": "application/json"},
        body={"query": query, "limit": max_results},
    )


def parse_hits(payload: dict[str, Any], max_results: int) -> list[dict[str, Any]]:
    data = payload.get("data") or {}
    rows = (data.get("web") or data.get("results") or []) if isinstance(data, dict) else data
    return [
        hit(item.get("url") or item.get("link"), item.get("title"), item.get("description") or item.get("snippet"))
        for item in rows or []
    ]


def fetch(spec: VendorSpec, url: str, objective: str, max_chars: int) -> VendorCall:
    if spec.request_config.get("mcp"):
        arguments = {"url": url, "formats": ["markdown"], "onlyMainContent": True, "objective": objective}
        call = _mcp_call(spec, "firecrawl_scrape", arguments)
        call.raw_response = _json(call.raw_response)
        return call
    return tool_api.request(
        method="POST", url="https://api.firecrawl.dev/v2/scrape",
        headers={"Authorization": f"Bearer {os.environ['FIRECRAWL_API_KEY']}", "Content-Type": "application/json"},
        body={"url": url, "formats": ["markdown"], "onlyMainContent": True},
    )


def read_page(spec: VendorSpec, url: str, payload: Any, max_chars: int) -> dict[str, Any]:
    """The /v2/scrape reply nests the page under `data`; the MCP scrape reply is the page itself."""
    payload = payload if isinstance(payload, dict) else {}
    item = payload.get("data") or payload
    metadata = item.get("metadata") or {}
    return page(spec, url, item.get("markdown") or "", metadata.get("sourceURL") or url, metadata.get("title") or "", max_chars)
