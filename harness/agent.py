"""GPT-5.6 company-discovery agent using vendor-backed function tools only."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urldefrag

from .firecrawl_mcp import FETCH_TOOLS, FREE_TOOLS, urls_in
from .search_tools import VENDORS, call_tool, fetch, mcp_instructions, mcp_tools, objective_search, search
from .tool_api import ModelCallError, StopTool, VendorAccountError, VendorCall, connect_ms


DEFAULT_MODEL = "gpt-5.6-sol"
DEFAULT_REASONING_EFFORT = "medium"
REASONING_EFFORTS = {"none", "low", "medium", "high", "xhigh", "max"}
# Standard list prices per million tokens: input, cached input, cache write (30-minute lifetime), output.
# gpt-6.1-sol: openai.com/index/introducing-gpt-6-2-astra-sol and the prompt-caching guide (cache write 1.25x input).
MODEL_LIST_PRICES: dict[str, tuple[float, float, float, float]] = {
    "gpt-5.6-sol": (5.0, 0.5, 6.25, 30.0),
    "gpt-6.1-sol": (2.0, 0.10, 2.50, 10.0),
}
PROTOCOL_VERSION = "company-research-agent-v2"
OUTPUT_SCHEMA_VERSION = "company-set-v1"
PARSER_VERSION = "structured-company-set-v1"
# What the model sees of a search-like MCP reply: the hit snippet cap (4000 chars) times the default 10 results.
MCP_SEARCH_REPLY_CHARS = 40_000

SYSTEM_PROMPT = """You are a company research agent. Identify companies that satisfy ALL
constraints in the user's question. Use the supplied vendor web_search tool to
form focused research queries. When web_fetch is available, use it only on an
exact URL returned by an earlier search when the snippet is insufficient.

Do not use prior knowledge as evidence. Do not include a company unless the
collected evidence supports every constraint. Prefer precision over padding.
Return each company once under its canonical public name, include its canonical
domain when known, cite the URLs supporting it, and briefly state the evidence.
An empty company list is valid when the evidence is insufficient."""

NO_SEARCH_PROMPT = """You are a company research agent. Identify companies that satisfy ALL
constraints in the user's question. No search or page tools are available in
this run: answer from what you already know.

Do not include a company unless you are confident it meets every constraint.
Prefer precision over padding. Return each company once under its canonical
public name, include its canonical domain when known, list any URLs you know
support it, and briefly state the evidence. An empty company list is valid
when you do not know."""

WEB_SEARCH_TOOL = {
    "type": "function",
    "name": "web_search",
    "description": "Search through the benchmark vendor. Use focused queries for missing evidence.",
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    },
    "strict": True,
}

WEB_FETCH_TOOL = {
    "type": "function",
    "name": "web_fetch",
    "description": "Fetch an exact URL returned by an earlier vendor web_search call.",
    "parameters": {
        "type": "object",
        "properties": {"url": {"type": "string"}},
        "required": ["url"],
        "additionalProperties": False,
    },
    "strict": True,
}

# For search APIs that take a research objective with a keyword query (adapter OBJECTIVE_SEARCH, e.g. Parallel): the
# model writes both, and writes the objective for each page fetch. Field descriptions follow the API's documentation.
OBJECTIVE_SEARCH_TOOL = {
    "type": "function",
    "name": "web_search",
    "description": WEB_SEARCH_TOOL["description"],
    "parameters": {
        "type": "object",
        "properties": {
            "objective": {"type": "string", "description": (
                "Natural-language description of the underlying question or goal driving the search. Used together "
                "with search_queries to focus results on the most relevant content. Should be self-contained with "
                "enough context to understand the intent of the search.")},
            "search_query": {"type": "string", "description": (
                "Concise keyword search query, 3-6 words each. Only one query is required. Used together with "
                "objective to focus results on the most relevant content.")},
        },
        "required": ["objective", "search_query"],
        "additionalProperties": False,
    },
    "strict": True,
}

OBJECTIVE_FETCH_TOOL = {
    "type": "function",
    "name": "web_fetch",
    "description": WEB_FETCH_TOOL["description"],
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string"},
            "objective": {"type": "string", "description": "What you need from the page."},
        },
        "required": ["url", "objective"],
        "additionalProperties": False,
    },
    "strict": True,
}

COMPANY_SET_SCHEMA = {
    "type": "object",
    "properties": {
        "companies": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "domain": {"type": ["string", "null"]},
                    "cited_urls": {"type": "array", "items": {"type": "string"}},
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "url": {"type": "string"},
                                "claim": {"type": "string"},
                            },
                            "required": ["url", "claim"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["name", "domain", "cited_urls", "evidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["companies"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class AgentConfig:
    model: str = DEFAULT_MODEL
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    max_turns: int = 8
    max_searches: int = 14
    max_results: int = 10
    max_searches_per_turn: int | None = 2
    max_fetches: int = 14
    max_fetches_per_turn: int | None = 2
    max_output_tokens: int = 6000
    model_input_usd_per_million: float | None = 5.0
    model_cached_input_usd_per_million: float | None = 0.5
    model_cache_write_usd_per_million: float | None = 6.25
    model_output_usd_per_million: float | None = 30.0

    def validate(self) -> None:
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if self.reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(
                f"reasoning_effort must be one of {sorted(REASONING_EFFORTS)}"
            )
        for name in ("max_turns", "max_results", "max_output_tokens"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.max_searches <= 0:
            raise ValueError("max_searches must be positive")
        if self.max_fetches < 0:
            raise ValueError("max_fetches cannot be negative")
        for name in ("max_searches_per_turn", "max_fetches_per_turn"):
            if getattr(self, name) is not None and getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive when supplied")
        for name in (
            "model_input_usd_per_million",
            "model_cached_input_usd_per_million",
            "model_cache_write_usd_per_million",
            "model_output_usd_per_million",
        ):
            if getattr(self, name) is not None and getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")


@dataclass
class SearchTrace:
    turn_index: int
    call_index: int
    tool_call_id: str
    query: str
    call: VendorCall


@dataclass
class FetchTrace:
    turn_index: int
    call_index: int
    tool_call_id: str
    url: str
    call: VendorCall


@dataclass
class AgentResult:
    question: str
    vendor_key: str
    final_response: str
    status: str
    error: str | None
    latency_ms: int
    searches: list[SearchTrace] = field(default_factory=list)
    fetches: list[FetchTrace] = field(default_factory=list)
    # Free MCP catalogue browsing (alexandria_library_search): recorded, never charged, capped at max_searches.
    catalogue_calls: list[SearchTrace] = field(default_factory=list)
    model_responses: list[dict[str, Any]] = field(default_factory=list)
    model_turn_ms: list[int] = field(default_factory=list)
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    output_tokens: int = 0
    model_usage: dict[str | None, tuple[int, int, int, int]] = field(default_factory=dict)
    model_cost_usd: float | None = None
    # Objective-search calls where the agent left `objective` empty and the harness sent the query / question.
    objective_fallbacks: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str | None = None

    def raw_model_payload(self) -> dict[str, Any]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "vendor_key": self.vendor_key,
            "responses": self.model_responses,
            "turn_count": len(self.model_responses),
            **({"objective_fallbacks": self.objective_fallbacks} if self.objective_fallbacks else {}),
            "usage": {
                "input_tokens": self.input_tokens,
                "cached_input_tokens": self.cached_input_tokens,
                "cache_write_input_tokens": self.cache_write_input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.input_tokens + self.output_tokens,
            },
        }


def prompt_sha256() -> str:
    return hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def _item_type(item: Any) -> str:
    return str(item.get("type") if isinstance(item, dict) else getattr(item, "type", "") or "")


def _function_calls(response: Any) -> list[Any]:
    return [item for item in (getattr(response, "output", None) or []) if _item_type(item) == "function_call"]


def _call_value(call: Any, key: str) -> str:
    value = call.get(key) if isinstance(call, dict) else getattr(call, key, "")
    return str(value or "")


def _arguments(call: Any) -> dict[str, Any]:
    raw = call.get("arguments") if isinstance(call, dict) else getattr(call, "arguments", "{}")
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _item_as_input(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    if hasattr(item, "model_dump"):
        return item.model_dump(mode="json", exclude_none=True)
    payload = {
        "type": getattr(item, "type", None),
        "id": getattr(item, "id", None),
        "call_id": getattr(item, "call_id", None),
        "name": getattr(item, "name", None),
        "arguments": getattr(item, "arguments", None),
        "status": getattr(item, "status", None),
    }
    return {key: value for key, value in payload.items() if value is not None}


def _tool_output(call: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function_call_output",
        "call_id": _call_value(call, "call_id") or _call_value(call, "id"),
        "output": json.dumps(payload, ensure_ascii=False),
    }


def _response_dict(response: Any) -> dict[str, Any]:
    if hasattr(response, "model_dump"):
        return response.model_dump(mode="json", exclude_none=True)
    if isinstance(response, dict):
        return response
    return {"output_text": str(getattr(response, "output_text", ""))}


def _usage(response: Any) -> tuple[int, int, int, int]:
    usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0, 0
    if isinstance(usage, dict):
        details = usage.get("input_tokens_details") or {}
        def detail_value(key: str) -> Any:
            return details.get(key) if isinstance(details, dict) else getattr(details, key, 0)

        return (
            int(usage.get("input_tokens") or 0),
            int(detail_value("cached_tokens") or 0),
            int(detail_value("cache_write_tokens") or 0),
            int(usage.get("output_tokens") or 0),
        )
    details = getattr(usage, "input_tokens_details", None)
    return (
        int(getattr(usage, "input_tokens", 0) or 0),
        int(getattr(details, "cached_tokens", 0) or 0),
        int(getattr(details, "cache_write_tokens", 0) or 0),
        int(getattr(usage, "output_tokens", 0) or 0),
    )


def _add_usage(model_usage: dict[str | None, tuple[int, int, int, int]], model: str | None, usage: tuple[int, int, int, int]) -> None:
    prior = model_usage.get(model, (0, 0, 0, 0))
    model_usage[model] = tuple(total + added for total, added in zip(prior, usage))


def model_cost_from_responses(config: AgentConfig, responses: list[dict[str, Any]]) -> float | None:
    model_usage: dict[str | None, tuple[int, int, int, int]] = {}
    for response in responses:
        _add_usage(model_usage, response.get("model"), _usage(response))
    return _model_cost(config, model_usage)


def _model_rates(config: AgentConfig, model: str | None) -> tuple[float | None, float | None, float | None, float | None]:
    if model == config.model:
        return (
            config.model_input_usd_per_million,
            config.model_cached_input_usd_per_million,
            config.model_cache_write_usd_per_million,
            config.model_output_usd_per_million,
        )
    if model in MODEL_LIST_PRICES:
        return MODEL_LIST_PRICES[model]
    raise ValueError(f"no list price for served model {model!r} (configured {config.model!r})")


def _model_cost(config: AgentConfig, model_usage: dict[str | None, tuple[int, int, int, int]]) -> float | None:
    total = 0.0
    for model, (input_tokens, cached_input_tokens, cache_write_input_tokens, output_tokens) in model_usage.items():
        rates = _model_rates(config, model)
        if any(rate is None for rate in rates):
            return None
        if cached_input_tokens + cache_write_input_tokens > input_tokens:
            raise ValueError("cached and cache-write input tokens exceed total input tokens")
        input_rate, cached_rate, cache_write_rate, output_rate = rates
        uncached_input_tokens = input_tokens - cached_input_tokens - cache_write_input_tokens
        total += (
            uncached_input_tokens * input_rate
            + cached_input_tokens * cached_rate
            + cache_write_input_tokens * cache_write_rate
            + output_tokens * output_rate
        ) / 1_000_000
    return round(total, 6)


def _flag_objective_fallback(result: AgentResult, tool: str, turn_index: int, call_index: int, target: str) -> None:
    """Record and announce a call sent without an agent-written objective."""
    stand_in = "query" if tool == "web_search" else "question"
    result.objective_fallbacks.append({
        "tool": tool, "turn_index": turn_index, "call_index": call_index, "target": target, "stand_in": stand_in,
    })
    print(
        f"[objective-fallback] {result.vendor_key} {tool} #{call_index} (turn {turn_index}): agent left objective "
        f"empty; sent the {stand_in} instead ({target[:120]})",
        file=sys.stderr, flush=True,
    )


def _mcp_budget_error(kind: str, used: int, cap: int, used_this_turn: int, cap_per_turn: int | None) -> str | None:
    if used >= cap:
        return f"{kind} budget exhausted; answer now"
    if cap_per_turn is not None and used_this_turn >= cap_per_turn:
        return f"per-turn {kind} budget exhausted"
    return None


def run_agent(
    question: str,
    *,
    vendor_key: str,
    client: Any,
    config: AgentConfig,
) -> AgentResult:
    """Execute one paid agent trial. Callers own all authorization safeguards."""
    config.validate()
    spec = VENDORS[vendor_key]
    allow_fetch = spec.web_search and (spec.native_fetch or spec.custom_fetch) and config.max_fetches > 0
    uses_objective = objective_search(vendor_key)
    search_tool = OBJECTIVE_SEARCH_TOOL if uses_objective else WEB_SEARCH_TOOL
    fetch_tool = OBJECTIVE_FETCH_TOOL if uses_objective else WEB_FETCH_TOOL
    # An MCP setup hands the model the server's own tools in place of web_search/web_fetch.
    mcp = mcp_tools(vendor_key, allow_fetch)
    mcp_names = {tool["name"] for tool in mcp or []}
    tools = mcp if mcp is not None else [*([search_tool] if spec.web_search else []), *([fetch_tool] if allow_fetch else [])]
    conversation: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT if spec.web_search else NO_SEARCH_PROMPT},
        # An MCP setup also gets the server's own instructions, after the harness prompt, as an MCP client adds them.
        *([{"role": "system", "content": mcp_instructions(vendor_key)}] if mcp and mcp_instructions(vendor_key) else []),
        {"role": "user", "content": question},
    ]
    allowed_fetch_urls: set[str] = set()
    result = AgentResult(question, vendor_key, "", "error", None, 0)
    connect_before = connect_ms()
    started = time.perf_counter()
    try:
        for turn_zero in range(config.max_turns):
            turn_index = turn_zero + 1
            searches_this_turn = 0
            fetches_this_turn = 0
            final_turn = turn_index == config.max_turns
            if final_turn:
                conversation.append({
                    "role": "system",
                    "content": "This is the final turn. Return the best supported company set now.",
                })
            request: dict[str, Any] = {
                "model": config.model,
                "reasoning": {"effort": config.reasoning_effort},
                "input": conversation,
                "max_output_tokens": config.max_output_tokens,
                "store": False,
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "company_set",
                        "strict": True,
                        "schema": COMPANY_SET_SCHEMA,
                    }
                },
            }
            if tools and not final_turn:
                request["tools"] = tools
            turn_connect_before = connect_ms()
            turn_started = time.perf_counter()
            try:
                response = client.responses.create(**request)
            except Exception as exc:  # noqa: BLE001 - our side, never the tool's miss
                raise ModelCallError(f"{type(exc).__name__}: {exc}") from exc
            result.model_turn_ms.append(round((time.perf_counter() - turn_started) * 1000 - (connect_ms() - turn_connect_before)))
            result.model_responses.append(_response_dict(response))
            served_model = result.model_responses[-1].get("model")
            usage = _usage(response)
            _add_usage(result.model_usage, served_model, usage)
            input_tokens, cached_input_tokens, cache_write_input_tokens, output_tokens = usage
            result.input_tokens += input_tokens
            result.cached_input_tokens += cached_input_tokens
            result.cache_write_input_tokens += cache_write_input_tokens
            result.output_tokens += output_tokens
            calls = _function_calls(response)
            if not calls:
                result.final_response = str(getattr(response, "output_text", "") or "").strip()
                if not result.final_response:
                    raise RuntimeError(f"model returned no structured output on turn {turn_index}")
                if spec.web_search and not any(trace.call.status == "ok" for trace in result.searches):
                    raise RuntimeError("model returned without a successful vendor web search")
                result.status = "ok"
                break

            for item in getattr(response, "output", None) or []:
                conversation.append(_item_as_input(item))
            for call in calls:
                name = _call_value(call, "name")
                call_id = _call_value(call, "call_id") or _call_value(call, "id")
                arguments = _arguments(call)
                if name in mcp_names:
                    # Data calls are charged as searches, a scrape as a fetch, catalogue browsing is free but capped.
                    if name in FETCH_TOOLS:
                        url = urldefrag(str(arguments.get("url") or ""))[0]
                        error = _mcp_budget_error("fetch", len(result.fetches), config.max_fetches,
                                                  fetches_this_turn, config.max_fetches_per_turn)
                        if not error and url not in allowed_fetch_urls:
                            error = "URL must exactly match one from an earlier tool result"
                    elif name in FREE_TOOLS:
                        error = _mcp_budget_error("catalogue", len(result.catalogue_calls), config.max_searches, 0, None)
                    else:
                        error = _mcp_budget_error("search", len(result.searches), config.max_searches,
                                                  searches_this_turn, config.max_searches_per_turn)
                    if error:
                        conversation.append(_tool_output(call, {"tool": name, "error": error}))
                        continue
                    vendor_call = call_tool(vendor_key, name, arguments)
                    if name in FETCH_TOOLS:
                        fetches_this_turn += 1
                        result.fetches.append(FetchTrace(turn_index, len(result.fetches) + 1, call_id, url, vendor_call))
                        text = (vendor_call.page or {}).get("text", "")
                    else:
                        records = result.catalogue_calls if name in FREE_TOOLS else result.searches
                        if name not in FREE_TOOLS:
                            searches_this_turn += 1
                        records.append(SearchTrace(turn_index, len(records) + 1, call_id, json.dumps(arguments), vendor_call))
                        text = str(vendor_call.raw_response or "")
                        allowed_fetch_urls.update(urls_in(text))
                        text = text[:MCP_SEARCH_REPLY_CHARS]
                    if vendor_call.account_error():
                        raise VendorAccountError(f"{vendor_key} {name}: {vendor_call.error}")
                    conversation.append(_tool_output(
                        call, {"tool": name, "result": text} if vendor_call.status == "ok" else {"tool": name, "error": vendor_call.error}
                    ))
                elif name == "web_search":
                    query = str(arguments.get("search_query") or arguments.get("query") or "").strip()
                    objective = str(arguments.get("objective") or "").strip() if uses_objective else ""
                    if not query:
                        conversation.append(_tool_output(call, {
                            "error": "search_query is required" if uses_objective else "query is required",
                        }))
                        continue
                    if len(result.searches) >= config.max_searches:
                        conversation.append(_tool_output(call, {"error": "search budget exhausted; answer now"}))
                        continue
                    if config.max_searches_per_turn is not None and searches_this_turn >= config.max_searches_per_turn:
                        conversation.append(_tool_output(call, {"error": "per-turn search budget exhausted"}))
                        continue
                    searches_this_turn += 1
                    search_kwargs: dict[str, Any] = {"max_results": config.max_results}
                    if uses_objective:
                        search_kwargs["objective"] = objective or None
                    vendor_call = search(vendor_key, query, **search_kwargs)
                    if uses_objective and not objective:
                        _flag_objective_fallback(result, "web_search", turn_index, len(result.searches) + 1, query)
                    trace = SearchTrace(turn_index, len(result.searches) + 1, call_id, query, vendor_call)
                    result.searches.append(trace)
                    if vendor_call.account_error():
                        raise VendorAccountError(f"{vendor_key} search: {vendor_call.error}")
                    for hit in vendor_call.hits or []:
                        if hit.get("url"):
                            allowed_fetch_urls.add(urldefrag(str(hit["url"]))[0])
                    output: dict[str, Any] = {
                        "vendor": vendor_key,
                        "query": query,
                        **({"objective": objective} if uses_objective else {}),
                        "hits": vendor_call.hits or [],
                        "error": vendor_call.error,
                    }
                    if vendor_call.knowledge:
                        output["knowledge"] = vendor_call.knowledge
                    conversation.append(_tool_output(call, output))
                elif name == "web_fetch":
                    url = str(arguments.get("url") or "").strip()
                    # Objective-search APIs: the agent writes the fetch objective; the question stands in when empty.
                    agent_fetch_objective = str(arguments.get("objective") or "").strip() if uses_objective else ""
                    fetch_fallback = uses_objective and not agent_fetch_objective
                    fetch_objective = agent_fetch_objective or question
                    normalized = urldefrag(url)[0]
                    if not allow_fetch:
                        conversation.append(_tool_output(call, {"error": "vendor-native web_fetch is unavailable"}))
                        continue
                    if len(result.fetches) >= config.max_fetches:
                        conversation.append(_tool_output(call, {"error": "fetch budget exhausted; answer now"}))
                        continue
                    if config.max_fetches_per_turn is not None and fetches_this_turn >= config.max_fetches_per_turn:
                        conversation.append(_tool_output(call, {"error": "per-turn fetch budget exhausted"}))
                        continue
                    if not url or normalized not in allowed_fetch_urls:
                        conversation.append(_tool_output(call, {"error": "URL must exactly match a prior search result"}))
                        continue
                    fetches_this_turn += 1
                    try:
                        vendor_call = fetch(vendor_key, url, objective=fetch_objective)
                    except StopTool:
                        raise
                    except Exception as exc:  # noqa: BLE001 - recorded, the trial continues
                        vendor_call = VendorCall("error", 0, {"url": url}, None, f"{type(exc).__name__}: {exc}", [], 0.0)
                    if fetch_fallback:
                        _flag_objective_fallback(result, "web_fetch", turn_index, len(result.fetches) + 1, url)
                    result.fetches.append(FetchTrace(turn_index, len(result.fetches) + 1, call_id, url, vendor_call))
                    if vendor_call.account_error():
                        raise VendorAccountError(f"{vendor_key} fetch: {vendor_call.error}")
                    conversation.append(_tool_output(call, {"page": vendor_call.page, "error": vendor_call.error}))
                else:
                    conversation.append(_tool_output(call, {"error": f"unknown tool {name}"}))
        else:
            raise RuntimeError("agent exhausted max_turns without a final company set")
    except Exception as exc:  # noqa: BLE001
        result.status = "error"
        result.error = f"{type(exc).__name__}: {exc}"
        result.stop_reason = exc.reason if isinstance(exc, StopTool) else None
    result.latency_ms = round((time.perf_counter() - started) * 1000 - (connect_ms() - connect_before))
    try:
        result.model_cost_usd = _model_cost(config, result.model_usage)
    except ValueError as exc:
        result.status = "error"
        result.error = f"{type(exc).__name__}: {exc}"
    return result


def result_manifest(result: AgentResult) -> dict[str, Any]:
    """Serializable local representation useful for tests and offline replay."""
    return {
        "question": result.question,
        "vendor_key": result.vendor_key,
        "final_response": result.final_response,
        "status": result.status,
        "error": result.error,
        "latency_ms": result.latency_ms,
        "model_turn_ms": result.model_turn_ms,
        "model_input_tokens": result.input_tokens,
        "model_cached_input_tokens": result.cached_input_tokens,
        "model_cache_write_input_tokens": result.cache_write_input_tokens,
        "model_output_tokens": result.output_tokens,
        "model_total_tokens": result.input_tokens + result.output_tokens,
        "model_turn_count": len(result.model_responses),
        "searches": [
            {**asdict(trace), "call": asdict(trace.call)} for trace in result.searches
        ],
        "fetches": [
            {**asdict(trace), "call": asdict(trace.call)} for trace in result.fetches
        ],
        "catalogue_calls": [
            {**asdict(trace), "call": asdict(trace.call)} for trace in result.catalogue_calls
        ],
        "raw_model_response": result.raw_model_payload(),
        "model_cost_usd": result.model_cost_usd,
        "objective_fallbacks": result.objective_fallbacks,
        "stop_reason": result.stop_reason,
    }
