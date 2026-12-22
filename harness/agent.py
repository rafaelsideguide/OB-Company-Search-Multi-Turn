"""GPT-5.6 company-discovery agent using vendor-backed function tools only."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urldefrag

from .firecrawl_mcp import (
    FirecrawlMcp,
    McpConnectionError,
    _extract_credits_from_obj,
    extract_mcp_credits as _mcp_credits,
    sanitize_call_arguments,
)
from .search_tools import VENDORS, fetch, objective_search, search
from .tool_api import ModelCallError, StopTool, VendorAccountError, VendorCall, connect_ms, hit, tool_config


DEFAULT_MODEL = "gpt-5.6-sol"
DEFAULT_REASONING_EFFORT = "medium"
REASONING_EFFORTS = {"none", "low", "medium", "high", "xhigh", "max"}
# Standard list prices per million tokens: input, cached input, cache write (30-minute lifetime), output.
# gpt-6.1-sol: openai.com/index/introducing-gpt-6-2-astra-sol and the prompt-caching guide (cache write 1.25x input).
# gpt-6.3-astra: developers.openai.com/api/docs/models/gpt-6.3-astra and /api/docs/pricing (Standard, up to 272K
# input tokens; checked 2026-12-16).
MODEL_LIST_PRICES: dict[str, tuple[float, float, float, float]] = {
    "gpt-5.6-sol": (5.0, 0.5, 6.25, 30.0),
    "gpt-6.1-sol": (2.0, 0.10, 2.50, 10.0),
    "gpt-6.3-astra": (8.0, 0.40, 10.0, 40.0),
}
PROTOCOL_VERSION = "company-research-agent-v3"
OUTPUT_SCHEMA_VERSION = "company-set-v1"
PARSER_VERSION = "structured-company-set-v1"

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

# openai_web_search (tools/openai.yaml): $10 per 1,000 web_search calls, developers.openai.com/api/docs/pricing.
NATIVE_USD_PER_SEARCH = 10 / 1000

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
    model_responses: list[dict[str, Any]] = field(default_factory=list)
    # The attempt that answered (httpx `elapsed`): an earlier failed try and the SDK's backoff are not in it.
    model_turn_ms: list[int] = field(default_factory=list)
    model_turn_wall_ms: list[int] = field(default_factory=list)  # the whole call, retries included
    model_turn_at: list[float] = field(default_factory=list)  # epoch seconds each turn's request went out
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    output_tokens: int = 0
    model_usage: dict[str | None, tuple[int, int, int, int]] = field(default_factory=dict)
    model_cost_usd: float | None = None
    # Objective-search calls where the agent left `objective` empty and the harness sent the query / question.
    objective_fallbacks: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str | None = None
    notes: list[str] = field(default_factory=list)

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
    return response if isinstance(response, dict) else response.model_dump(mode="json", exclude_none=True)


def _final_answer(response: dict[str, Any]) -> str:
    """The turn's answer: every message not labelled commentary. A commentary line beside it is not the answer."""
    return "".join(
        part.get("text", "")
        for item in response.get("output") or []
        if item.get("type") == "message" and item.get("phase") != "commentary"
        for part in item.get("content") or []
        if part.get("type") == "output_text"
    ).strip()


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


def _budget(config: AgentConfig, allow_fetch: bool) -> str:
    """Stated up front: without it the model read a refused over-the-limit call as the end of its searches."""
    def limit(total: int, per_turn: int | None, noun: str) -> str:
        return f"{total} {noun}" + (f", at most {per_turn} in one turn" if per_turn is not None else "")

    limits = [limit(config.max_searches, config.max_searches_per_turn, "searches")]
    if allow_fetch:
        limits.append(limit(config.max_fetches, config.max_fetches_per_turn, "page fetches"))
    return (f"Budget: {config.max_turns} turns, the last one only for the answer; {'; '.join(limits)}. "
            "A call over the per-turn limit does not run; make it again in a later turn.")


def _not_run_this_turn(config: AgentConfig, result: AgentResult, turn_index: int, noun: str, per_turn: int) -> dict[str, Any]:
    used, total = (len(result.searches), config.max_searches) if noun == "searches" else (len(result.fetches), config.max_fetches)
    tool_turns_left = config.max_turns - turn_index - 1  # the last turn is for the answer only
    later = "make this call again in a later turn" if tool_turns_left else "no later turn can call tools; answer next turn"
    return {
        "error": f"not run: at most {per_turn} {noun} run in one turn; {later}",
        f"{noun.replace(' ', '_')}_left": total - used,
        "turns_left_for_tools": tool_turns_left,
    }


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
    if spec.native_search:
        return _run_native(question, vendor_key=vendor_key, client=client, config=config)
    if spec.mcp_search:
        return _run_mcp(question, vendor_key=vendor_key, client=client, config=config)
    allow_fetch = spec.web_search and spec.native_fetch and config.max_fetches > 0
    uses_objective = objective_search(vendor_key)
    search_tool = OBJECTIVE_SEARCH_TOOL if uses_objective else WEB_SEARCH_TOOL
    fetch_tool = OBJECTIVE_FETCH_TOOL if uses_objective else WEB_FETCH_TOOL
    tools = [*([search_tool] if spec.web_search else []), *([fetch_tool] if allow_fetch else [])]
    conversation: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT if spec.web_search else NO_SEARCH_PROMPT},
        *([{"role": "system", "content": _budget(config, allow_fetch)}] if tools else []),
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
            turn_sent_at = time.time()
            turn_connect_before = connect_ms()
            turn_started = time.perf_counter()
            try:
                raw = client.responses.with_raw_response.create(**request)
                response = raw.parse()
            except Exception as exc:  # noqa: BLE001 - our side, never the tool's miss
                raise ModelCallError(f"{type(exc).__name__}: {exc}") from exc
            result.model_turn_wall_ms.append(
                round((time.perf_counter() - turn_started) * 1000 - (connect_ms() - turn_connect_before)))
            result.model_turn_ms.append(round(raw.elapsed.total_seconds() * 1000))
            result.model_turn_at.append(turn_sent_at)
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
                result.final_response = _final_answer(result.model_responses[-1])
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
                if name == "web_search":
                    query = str(arguments.get("search_query") or arguments.get("query") or "").strip()
                    objective = str(arguments.get("objective") or "").strip() if uses_objective else ""
                    if not query:
                        conversation.append(_tool_output(call, {
                            "error": "search_query is required" if uses_objective else "query is required",
                        }))
                        continue
                    if len(result.searches) >= config.max_searches:
                        conversation.append(_tool_output(call, {"error": f"not run: all {config.max_searches} searches are used"}))
                        continue
                    if config.max_searches_per_turn is not None and searches_this_turn >= config.max_searches_per_turn:
                        conversation.append(_tool_output(call, _not_run_this_turn(
                            config, result, turn_index, "searches", config.max_searches_per_turn)))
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
                        conversation.append(_tool_output(call, {"error": f"not run: all {config.max_fetches} page fetches are used"}))
                        continue
                    if config.max_fetches_per_turn is not None and fetches_this_turn >= config.max_fetches_per_turn:
                        conversation.append(_tool_output(call, _not_run_this_turn(
                            config, result, turn_index, "page fetches", config.max_fetches_per_turn)))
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
    # Retries are ours, not the answer's: the model's failed tries and backoff, and a vendor call's failed attempts and
    # the pauses between them, leave the item's time as they leave each turn's and each call's.
    model_retry_ms = sum(wall - ms for wall, ms in zip(result.model_turn_wall_ms, result.model_turn_ms, strict=True))
    vendor_retry_ms = sum(a["latency_ms"] for t in [*result.searches, *result.fetches] for a in t.call.attempts[:-1]
                          if a.get("latency_ms") is not None)
    vendor_retry_ms += sum(a.get("backoff_ms", 0) for t in [*result.searches, *result.fetches] for a in t.call.attempts)
    result.latency_ms = round((time.perf_counter() - started) * 1000 - (connect_ms() - connect_before) - model_retry_ms
                              - vendor_retry_ms)
    try:
        result.model_cost_usd = _model_cost(config, result.model_usage)
    except ValueError as exc:
        result.status = "error"
        result.error = f"{type(exc).__name__}: {exc}"
    return result


def _run_native(question: str, *, vendor_key: str, client: Any, config: AgentConfig) -> AgentResult:
    """openai_web_search: the vendor agent's prompt and answer schema in one Responses call with OpenAI's hosted
    web_search, capped at the run's search budget (max_tool_calls). OpenAI runs the searches inside the call, so there
    is no per-turn limit and no per-search latency. Each search is recorded as a search trace priced at
    NATIVE_USD_PER_SEARCH. open_page and find_in_page actions count toward max_tool_calls but are not billed as
    searches: they are kept in notes. The output ceiling is the vendor agent's whole budget (max_turns x
    max_output_tokens)."""
    result = AgentResult(question, vendor_key, "", "error", None, 0)
    request: dict[str, Any] = {
        "model": config.model,
        "reasoning": {"effort": config.reasoning_effort},
        "input": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "system", "content": f"Budget: {config.max_searches} web searches."},
            {"role": "user", "content": question},
        ],
        "tools": [{"type": "web_search"}],
        "max_tool_calls": config.max_searches,
        "parallel_tool_calls": False,  # with parallel calls the model can go past max_tool_calls
        "include": ["web_search_call.action.sources"],
        "max_output_tokens": config.max_turns * config.max_output_tokens,
        "store": False,
        "text": {"format": {"type": "json_schema", "name": "company_set", "strict": True, "schema": COMPANY_SET_SCHEMA}},
    }
    connect_before = connect_ms()
    started = time.perf_counter()
    try:
        turn_sent_at = time.time()
        try:
            raw = client.responses.with_raw_response.create(**request)
            response = raw.parse()
        except Exception as exc:  # noqa: BLE001 - our side, never the tool's miss
            raise ModelCallError(f"{type(exc).__name__}: {exc}") from exc
        result.model_turn_wall_ms.append(round((time.perf_counter() - started) * 1000 - (connect_ms() - connect_before)))
        result.model_turn_ms.append(round(raw.elapsed.total_seconds() * 1000))
        result.model_turn_at.append(turn_sent_at)
        payload = _response_dict(response)
        result.model_responses.append(payload)
        usage = _usage(response)
        _add_usage(result.model_usage, payload.get("model"), usage)
        result.input_tokens, result.cached_input_tokens, result.cache_write_input_tokens, result.output_tokens = usage
        for item in payload.get("output") or []:
            if item.get("type") != "web_search_call":
                continue
            action = item.get("action") or {}
            kind = action.get("type") or "search"
            if kind != "search":
                result.notes.append(f"native {kind}: {action.get('url') or action.get('pattern') or ''}".strip())
                continue
            ok = item.get("status") in (None, "completed")
            query = str(action.get("query") or "")
            hits = [hit(source.get("url"), source.get("title"), "") for source in action.get("sources") or []
                    if str(source.get("url") or "").startswith("http")]
            call = VendorCall("ok" if ok else "error", 0, {"query": query}, action,
                              None if ok else f"web_search_call {item.get('status')}", [], NATIVE_USD_PER_SEARCH, hits)
            result.searches.append(SearchTrace(1, len(result.searches) + 1, str(item.get("id") or ""), query, call))
        if len(result.searches) > config.max_searches:
            result.notes.append(f"over budget: {len(result.searches)} searches, budget {config.max_searches}")
        result.final_response = _final_answer(payload)
        if not result.final_response:
            raise RuntimeError(f"model returned no structured output (status {payload.get('status')})")
        if not any(trace.call.status == "ok" for trace in result.searches):
            raise RuntimeError("model returned without a successful web search")
        result.status = "ok"
    except Exception as exc:  # noqa: BLE001
        result.status = "error"
        result.error = f"{type(exc).__name__}: {exc}"
    model_retry_ms = sum(wall - ms for wall, ms in zip(result.model_turn_wall_ms, result.model_turn_ms, strict=True))
    result.latency_ms = round((time.perf_counter() - started) * 1000 - (connect_ms() - connect_before) - model_retry_ms)
    try:
        result.model_cost_usd = _model_cost(config, result.model_usage)
    except ValueError as exc:
        result.status = "error"
        result.error = f"{type(exc).__name__}: {exc}"
    return result


MCP_RESULT_CHARS = 32_000
_MCP_ACCOUNT_STATUSES = {401, 402, 403}
_MCP_ACCOUNT_PHRASES = (
    "api key is invalid",
    "invalid api key",
    "revoked",
    "insufficient credits",
    "payment required",
    "unauthorized",
)


def _run_mcp(
    question: str,
    *,
    vendor_key: str,
    client: Any,
    config: AgentConfig,
    mcp: Any = None,
) -> AgentResult:
    """Firecrawl MCP (Scout + Alexandria): the same model, prompt, schema, and search budget over Firecrawl's
    hosted MCP tools (`firecrawl_search`, `people_company_search`, `people_company_enrich`,
    `alexandria_library_search`, `alexandria_library_read`). Free catalogue lookups (`alexandria_library_search`)
    do not consume the paid search budget; paid data calls count against `config.max_searches` and
    `config.max_searches_per_turn` (batched `alexandria_library_read` calls charge `len(calls)`). Each call is
    priced from exact credits reported at the Standard annual credit rate (`tools/firecrawl.yaml`)."""
    spec = VENDORS[vendor_key]
    allow_fetch = spec.native_fetch and config.max_fetches > 0
    credit_usd = float(tool_config("firecrawl")["usd_per_credit"])
    result = AgentResult(question, vendor_key, "", "error", None, 0)
    connect_before = connect_ms()
    started = time.perf_counter()
    try:
        mcp_client = mcp or FirecrawlMcp.from_env(tools=spec.request_config.get("tools"))
        try:
            mcp_client.connect()
        except McpConnectionError as exc:
            err_lower = str(exc).lower()
            if exc.http_status in _MCP_ACCOUNT_STATUSES or any(p in err_lower for p in _MCP_ACCOUNT_PHRASES):
                raise VendorAccountError(f"{vendor_key} connect (HTTP {exc.http_status}): {exc}") from exc
            raise
        if isinstance(mcp_client, FirecrawlMcp):
            tools = mcp_client.tool_specs(allow_fetch=allow_fetch, max_results=config.max_results)
        else:
            tools = mcp_client.tool_specs(allow_fetch=allow_fetch)
        instructions = mcp_client.system_instructions(allow_fetch=allow_fetch)
        free_names = [t["name"] for t in tools if mcp_client.is_free(t["name"])]
        paid_names = [t["name"] for t in tools if not mcp_client.is_free(t["name"])]
        batch_note = (
            " Batched alexandria_library_read calls count as one search per entry in calls."
            if "alexandria_library_read" in paid_names
            else ""
        )
        if free_names and paid_names:
            mcp_budget_note = (
                f" Catalogue lookups ({', '.join(free_names)}) are free, do not consume the search budget, "
                f"and can run in the same turn alongside paid calls; "
                f"data calls ({', '.join(paid_names)}) each count as one search.{batch_note}"
            )
        elif paid_names:
            mcp_budget_note = f" Data calls ({', '.join(paid_names)}) each count as one search.{batch_note}"
        else:
            mcp_budget_note = ""
        conversation: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *([{"role": "system", "content": instructions}] if instructions else []),
            {"role": "system", "content": _budget(config, allow_fetch) + mcp_budget_note},
            {"role": "user", "content": question},
        ]
        paid_searches = 0
        free_lookups = 0
        for turn_zero in range(config.max_turns):
            turn_index = turn_zero + 1
            paid_this_turn = 0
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
            turn_sent_at = time.time()
            turn_connect_before = connect_ms()
            turn_started = time.perf_counter()
            try:
                raw = client.responses.with_raw_response.create(**request)
                response = raw.parse()
            except Exception as exc:  # noqa: BLE001
                raise ModelCallError(f"{type(exc).__name__}: {exc}") from exc
            result.model_turn_wall_ms.append(
                round((time.perf_counter() - turn_started) * 1000 - (connect_ms() - turn_connect_before)))
            result.model_turn_ms.append(round(raw.elapsed.total_seconds() * 1000))
            result.model_turn_at.append(turn_sent_at)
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
                result.final_response = _final_answer(result.model_responses[-1])
                if not result.final_response:
                    raise RuntimeError(f"model returned no structured output on turn {turn_index}")
                if not any(trace.call.status == "ok" for trace in result.searches):
                    raise RuntimeError("model returned without a successful MCP tool call")
                result.status = "ok"
                break

            for item in getattr(response, "output", None) or []:
                conversation.append(_item_as_input(item))
            is_fetch_fn = getattr(mcp_client, "is_fetch", lambda tool_name: tool_name == "firecrawl_scrape")
            for call in calls:
                name = _call_value(call, "name")
                call_id = _call_value(call, "call_id") or _call_value(call, "id")
                arguments = _arguments(call)
                if is_fetch_fn(name) and not allow_fetch:
                    conversation.append(_tool_output(call, {
                        "error": "not run: page fetching is disabled in search-only mode",
                    }))
                    continue
                is_free = mcp_client.is_free(name)
                n_ops = 1
                if is_free:
                    if free_lookups >= config.max_searches:
                        conversation.append(_tool_output(call, {
                            "error": f"not run: all {config.max_searches} free catalogue lookups are used",
                        }))
                        continue
                else:
                    raw_calls = arguments.get("calls") if name == "alexandria_library_read" else None
                    n_ops = len(raw_calls) if isinstance(raw_calls, list) and len(raw_calls) > 0 else 1
                    remaining = config.max_searches - paid_searches
                    if remaining <= 0:
                        conversation.append(_tool_output(call, {
                            "error": f"not run: all {config.max_searches} searches are used",
                        }))
                        continue
                    if n_ops > remaining:
                        conversation.append(_tool_output(call, {
                            "error": (
                                f"not run: {name} requested {n_ops} calls but only {remaining} search(es) "
                                f"remain in budget; reduce calls to at most {remaining}"
                            ),
                            "searches_left": remaining,
                        }))
                        continue
                    if config.max_searches_per_turn is not None and paid_this_turn + n_ops > config.max_searches_per_turn:
                        tool_turns_left = config.max_turns - turn_index - 1
                        later = ("make this call again in a later turn" if tool_turns_left
                                 else "no later turn can call tools; answer next turn")
                        turn_remaining = config.max_searches_per_turn - paid_this_turn
                        if paid_this_turn == 0 and n_ops > config.max_searches_per_turn:
                            err_msg = (
                                f"not run: {name} requested {n_ops} calls but at most {config.max_searches_per_turn} "
                                f"searches run in one turn; reduce calls to at most {config.max_searches_per_turn}"
                            )
                        else:
                            err_msg = f"not run: at most {config.max_searches_per_turn} searches run in one turn; {later}"
                        conversation.append(_tool_output(call, {
                            "error": err_msg,
                            "searches_left": remaining,
                            "searches_left_this_turn": max(0, turn_remaining),
                            "turns_left_for_tools": tool_turns_left,
                        }))
                        continue
                    paid_this_turn += n_ops

                clean_args = sanitize_call_arguments(
                    name, arguments, allow_fetch=allow_fetch, max_results=config.max_results
                )
                mcp_call = mcp_client.call(name, clean_args)
                err_lower = (mcp_call.error or "").lower()
                if mcp_call.error and (
                    mcp_call.http_status in _MCP_ACCOUNT_STATUSES
                    or any(phrase in err_lower for phrase in _MCP_ACCOUNT_PHRASES)
                ):
                    raise VendorAccountError(f"{vendor_key} {name} (HTTP {mcp_call.http_status}): {mcp_call.error}")

                if mcp_call.is_error or is_free:
                    credits: float | None = 0.0
                else:
                    credits = _mcp_credits(mcp_call.text, name, raw=mcp_call.raw, arguments=clean_args)
                if credits is None:
                    cost_usd: float | None = None
                    note = (
                        f"missing credits on paid MCP tool {name} (call #{len(result.searches) + 1}); "
                        f"cost_usd left unknown"
                    )
                    result.notes.append(note)
                    print(f"[mcp-billing] {vendor_key}: {note}", file=sys.stderr)
                else:
                    cost_usd = round(credits * credit_usd, 6)
                attempts = getattr(mcp_call, "attempts", None) or [
                    {"attempt": 1, "status_code": mcp_call.http_status, "latency_ms": mcp_call.elapsed_ms}
                ]
                vendor_call = VendorCall(
                    status="error" if mcp_call.is_error else "ok",
                    latency_ms=mcp_call.elapsed_ms,
                    raw_request={"tool": name, "arguments": clean_args},
                    raw_response=mcp_call.raw if mcp_call.raw is not None else mcp_call.text[:MCP_RESULT_CHARS],
                    error=mcp_call.error,
                    attempts=attempts,
                    cost_usd=cost_usd,
                )
                label = f"{name}: {json.dumps(clean_args, ensure_ascii=False)[:200]}"
                result.searches.append(SearchTrace(turn_index, len(result.searches) + 1, call_id, label, vendor_call))
                if not mcp_call.is_error:
                    if is_free:
                        free_lookups += 1
                    else:
                        paid_searches += n_ops
                conversation.append(_tool_output(call, {
                    "tool": name,
                    "result": mcp_call.text[:MCP_RESULT_CHARS] if not mcp_call.is_error else "",
                    "error": mcp_call.error,
                }))
        else:
            raise RuntimeError("agent exhausted max_turns without a final company set")
    except Exception as exc:  # noqa: BLE001
        result.status = "error"
        result.error = f"{type(exc).__name__}: {exc}"
        result.stop_reason = exc.reason if isinstance(exc, StopTool) else None
    model_retry_ms = sum(wall - ms for wall, ms in zip(result.model_turn_wall_ms, result.model_turn_ms, strict=True))
    result.latency_ms = round((time.perf_counter() - started) * 1000 - (connect_ms() - connect_before) - model_retry_ms)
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
        "model_turn_wall_ms": result.model_turn_wall_ms,
        "model_turn_at": result.model_turn_at,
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
        "raw_model_response": result.raw_model_payload(),
        "model_cost_usd": result.model_cost_usd,
        "objective_fallbacks": result.objective_fallbacks,
        "stop_reason": result.stop_reason,
        **({"notes": result.notes} if result.notes else {}),
    }
