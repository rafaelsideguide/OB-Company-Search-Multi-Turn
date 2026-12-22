"""Offline search contract for Firecrawl with enrichment."""
import json
import os
import unittest
from unittest.mock import patch

from harness import search_tools, tool_api
from harness.agent import AgentConfig, run_agent
from harness.tests.test_you import _SearchOnceClient


PAYLOAD = {"success": True, "creditsUsed": 7, "data": {
    "web": [{"url": f"https://example.com/{i}", "title": f"Web {i}", "description": f"Snippet {i}"} for i in range(10)],
    "additionalResults": [{"type": "company", "data": {"url": "https://www.ycombinator.com/companies/acme",
                           "title": "Acme (W16)", "summary": "https://acme.com | HQ: Lehi, UT", "vertical": "b2b"},
                           "url": "https://www.ycombinator.com/companies/acme", "title": "Acme (W16)",
                           "summary": "https://acme.com | HQ: Lehi, UT"}],
}}


class FirecrawlContracts(unittest.TestCase):
    def test_search_sends_enrichment_and_keeps_ten_hits(self):
        reply = tool_api.VendorCall("ok", 1, {}, PAYLOAD, None, [{"attempt": 1, "status_code": 200}], None)
        with patch.dict(os.environ, {"FIRECRAWL_API_KEY": "test-key"}), \
                patch.object(tool_api, "request", return_value=reply) as call:
            result = search_tools.search("firecrawl", "Acme?", max_results=10)
        self.assertEqual(call.call_args.kwargs["body"], {"enrichment": True, "query": "Acme?", "limit": 10})
        self.assertEqual(len(result.hits), 10)
        self.assertEqual(result.knowledge, [{"type": "company", "url": "https://www.ycombinator.com/companies/acme",
                                             "title": "Acme (W16)", "summary": "https://acme.com | HQ: Lehi, UT",
                                             "vertical": "b2b"}])

    def test_enrichment_results_reach_the_agent(self):
        reply = tool_api.VendorCall("ok", 1, {}, PAYLOAD, None, [{"attempt": 1, "status_code": 200}], None)
        client = _SearchOnceClient()
        with patch.dict(os.environ, {"FIRECRAWL_API_KEY": "test-key"}), patch.object(tool_api, "request", return_value=reply):
            result = run_agent("Find companies", vendor_key="firecrawl", client=client,
                               config=AgentConfig(max_fetches=0, max_fetches_per_turn=None))
        self.assertEqual(result.status, "ok")
        seen = [json.loads(item["output"]) for item in client.inputs[-1] if item.get("type") == "function_call_output"]
        self.assertEqual(len(seen[0]["hits"]), 10)
        self.assertEqual(seen[0]["knowledge"][0]["summary"], "https://acme.com | HQ: Lehi, UT")

    def test_call_priced_from_credits_used(self):
        for credits, cost in ((7, 0.00581), (2, 0.00166), (0, 0.0), (None, 0.00166)):
            payload = {**PAYLOAD, "creditsUsed": credits} if credits is not None else {"data": PAYLOAD["data"]}
            reply = tool_api.VendorCall("ok", 1, {}, payload, None, [{"attempt": 1, "status_code": 200}], None)
            with self.subTest(credits=credits), patch.dict(os.environ, {"FIRECRAWL_API_KEY": "test-key"}), \
                    patch.object(tool_api, "request", return_value=reply):
                self.assertAlmostEqual(search_tools.search("firecrawl", "Acme?", max_results=10).cost_usd, cost)

    def test_enrichment_uses_attached_to_url_fallback(self):
        from harness.adapters import firecrawl
        payload = {"data": {"additionalResults": [{"role": "enrichment", "type": "company",
                                                   "attachedToUrl": "https://acme.com", "summary": "HQ: Toronto"}]}}
        self.assertEqual(firecrawl.parse_knowledge(payload, 10),
                         [{"type": "company", "url": "https://acme.com", "title": "", "summary": "HQ: Toronto"}])

    def test_no_enrichment_rows_means_no_knowledge(self):
        from harness.adapters import firecrawl
        self.assertEqual(firecrawl.parse_knowledge({"data": {"web": []}}, 10), [])


class _FakeMcp:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def connect(self):
        return None

    def tool_specs(self, *, allow_fetch=False):
        return [
            {"type": "function", "name": "firecrawl_search", "description": "Search web", "parameters": {"type": "object", "properties": {}}, "strict": False},
            {"type": "function", "name": "people_company_search", "description": "Search companies", "parameters": {"type": "object", "properties": {}}, "strict": False},
            {"type": "function", "name": "people_company_enrich", "description": "Enrich companies", "parameters": {"type": "object", "properties": {}}, "strict": False},
            {"type": "function", "name": "alexandria_library_search", "description": "Find providers", "parameters": {"type": "object", "properties": {}}, "strict": False},
            {"type": "function", "name": "alexandria_library_read", "description": "Read provider", "parameters": {"type": "object", "properties": {}}, "strict": False},
        ]

    def system_instructions(self, *, allow_fetch=False):
        return "Prefer Alexandria providers for structured company data."

    def is_free(self, name):
        return name == "alexandria_library_search"

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        return self._responses.pop(0)


class _ScriptedClient:
    def __init__(self, turns):
        from datetime import timedelta
        self._turns = list(turns)
        self._timedelta = timedelta
        self.inputs = []
        self.responses = self
        self.with_raw_response = self

    def create(self, **kwargs):
        self.inputs.append(list(kwargs["input"]))
        turn = self._turns.pop(0)
        elapsed = self._timedelta(milliseconds=25)

        class _Raw:
            def __init__(self):
                self.elapsed = elapsed

            def parse(self):
                return turn

        return _Raw()


class FirecrawlMcpContracts(unittest.TestCase):
    def test_mcp_loop_runs_alexandria_and_search_and_scores_on_board(self):
        from dataclasses import asdict
        from types import SimpleNamespace
        from harness.agent import _run_mcp, result_manifest
        from harness.firecrawl_mcp import McpCall
        from harness.search_tools import VENDORS
        from judge.leaderboard import build_leaderboard

        mcp = _FakeMcp([
            McpCall("alexandria_library_search", {"query": "companies"}, json.dumps({"items": [{"id": "aviato/companies/funding-rounds"}]}), False, 200, 10),
            McpCall("alexandria_library_read", {"provider": "aviato"}, json.dumps({"creditsCost": 5, "records": [{"name": "Acme"}]}), False, 200, 30),
            McpCall("firecrawl_search", {"query": "Acme seed Khosla"}, json.dumps({"creditsUsed": 2, "data": {"web": []}}), False, 200, 20),
        ])
        turn1 = SimpleNamespace(
            output=[
                {"type": "function_call", "call_id": "c1", "name": "alexandria_library_search", "arguments": json.dumps({"query": "companies"})},
                {"type": "function_call", "call_id": "c2", "name": "alexandria_library_read", "arguments": json.dumps({"provider": "aviato"})},
                {"type": "function_call", "call_id": "c3", "name": "firecrawl_search", "arguments": json.dumps({"query": "Acme seed Khosla"})},
            ],
            usage={"input_tokens": 1000, "output_tokens": 200},
            model_dump=lambda **_: {
                "model": "gpt-6.1-sol",
                "output": [],
                "usage": {"input_tokens": 1000, "output_tokens": 200},
            },
        )
        final_json = json.dumps({"companies": [{"name": "Acme", "domain": "acme.com", "cited_urls": ["https://acme.com"], "evidence": [{"url": "https://acme.com", "claim": "Matches all constraints"}]}]})
        turn2 = SimpleNamespace(
            output=[],
            usage={"input_tokens": 1200, "output_tokens": 100},
            model_dump=lambda **_: {
                "model": "gpt-6.1-sol",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": final_json}]}],
                "usage": {"input_tokens": 1200, "output_tokens": 100},
            },
        )
        cfg = AgentConfig(model="gpt-6.1-sol", max_fetches=0, max_fetches_per_turn=None)
        res = _run_mcp("Find companies", vendor_key="firecrawl_mcp", client=_ScriptedClient([turn1, turn2]), config=cfg, mcp=mcp)
        self.assertEqual(res.status, "ok")
        self.assertEqual(len(res.searches), 3)
        self.assertAlmostEqual(res.searches[0].call.cost_usd, 0.0)
        self.assertAlmostEqual(res.searches[1].call.cost_usd, 5 * 0.00083)
        self.assertAlmostEqual(res.searches[2].call.cost_usd, 2 * 0.00083)

        artifact = {
            "schema_version": "multi-turn-company-search-run-v1",
            "dataset": {"slug": "val", "content_sha256": "abc"},
            "research_mode": "search_only",
            "vendor_key": "firecrawl_mcp",
            "vendor": VENDORS["firecrawl_mcp"].public_dict(),
            "case": {"case_key": "q1", "question": "Find companies", "gold": [{"entity_key": "acme", "name": "Acme", "domain": "acme.com", "aliases": []}]},
            "trial_index": 1,
            "agent_config": asdict(cfg),
            "result": result_manifest(res),
            "parsed_companies": [{"name": "Acme", "domain": "acme.com", "cited_urls": ["https://acme.com"], "evidence": []}],
            "parse_error": None,
        }
        board = build_leaderboard([artifact], expected_trials=1)
        row = board["boards"]["search_only"][0]
        self.assertEqual(row["vendor_key"], "firecrawl_mcp")
        self.assertEqual(row["f1"]["mean_pct"], 100.0)

    def test_mcp_revoked_key_on_http_200_stops_tool(self):
        from types import SimpleNamespace
        from harness.agent import _run_mcp
        from harness.firecrawl_mcp import McpCall

        mcp = _FakeMcp([McpCall("firecrawl_search", {"query": "Acme"}, "API key is invalid or revoked", True, 200, 15, error="API key is invalid or revoked")])
        turn1 = SimpleNamespace(
            output=[{"type": "function_call", "call_id": "c1", "name": "firecrawl_search", "arguments": json.dumps({"query": "Acme"})}],
            usage={"input_tokens": 500, "output_tokens": 50},
            model_dump=lambda **_: {"model": "gpt-6.1-sol", "output": [], "usage": {"input_tokens": 500, "output_tokens": 50}},
        )
        cfg = AgentConfig(model="gpt-6.1-sol", max_fetches=0, max_fetches_per_turn=None)
        res = _run_mcp("Find companies", vendor_key="firecrawl_mcp", client=_ScriptedClient([turn1]), config=cfg, mcp=mcp)
        self.assertEqual(res.status, "error")
        self.assertEqual(res.stop_reason, "tool key refused or out of credit")

    def test_firecrawl_mcp_config_exposes_company_waterfall_and_alexandria_tools(self):
        from harness.search_tools import VENDORS

        self.assertEqual(
            VENDORS["firecrawl_mcp"].request_config["tools"],
            [
                "firecrawl_search",
                "people_company_search",
                "people_company_enrich",
                "alexandria_library_search",
                "alexandria_library_read",
            ],
        )

    def test_long_tool_descriptions_keep_1024_cap_and_preserve_tail_in_instructions(self):
        from harness.firecrawl_mcp import FirecrawlMcp, MAX_TOOL_DESCRIPTION

        tail_marker = "Authenticated search combines web results and Alexandria provider matches."
        long_desc = ("Web search guidance. " * 60) + tail_marker
        self.assertGreater(len(long_desc), MAX_TOOL_DESCRIPTION)

        mcp = FirecrawlMcp(api_key="test-key", tools=("firecrawl_search", "firecrawl_scrape"))
        mcp.instructions = "Base server instructions."
        mcp._specs = [
            {"name": "firecrawl_search", "description": long_desc, "inputSchema": {"type": "object", "properties": {}}},
            {"name": "firecrawl_scrape", "description": ("Scrape " * 250) + "FETCH_TAIL", "inputSchema": {"type": "object", "properties": {}}},
        ]
        specs = mcp.tool_specs(allow_fetch=False)
        self.assertEqual([s["name"] for s in specs], ["firecrawl_search"])
        self.assertLessEqual(len(specs[0]["description"]), MAX_TOOL_DESCRIPTION)
        self.assertNotIn(tail_marker, specs[0]["description"])

        instructions = mcp.system_instructions(allow_fetch=False)
        self.assertIn("Base server instructions.", instructions)
        self.assertIn("firecrawl_search (continued):", instructions)
        self.assertIn(tail_marker, instructions)
        self.assertNotIn("FETCH_TAIL", instructions)

    def test_mcp_credits_prices_people_company_search_and_enrich_exactly(self):
        from harness.agent import _mcp_credits

        # people_company_search reports top-level `credits`
        self.assertEqual(_mcp_credits(json.dumps({"results": [], "credits": 12}), "people_company_search"), 12.0)
        # Fallback to providers[].credits when top-level `credits` is absent
        self.assertEqual(
            _mcp_credits(json.dumps({"providers": [{"name": "a", "credits": 3}, {"name": "b", "credits": 4}]}), "people_company_search"),
            7.0,
        )
        # people_company_enrich reports `credits_used`
        self.assertEqual(_mcp_credits(json.dumps({"companies": [], "credits_used": 9}), "people_company_enrich"), 9.0)
        # structuredContent fallback when text is non-JSON
        self.assertEqual(
            _mcp_credits("summary text", "people_company_search", raw={"structuredContent": {"credits": 6}}),
            6.0,
        )

    def test_mcp_budget_note_lists_all_paid_tools_and_same_turn_batching(self):
        from types import SimpleNamespace
        from harness.agent import _run_mcp
        from harness.firecrawl_mcp import McpCall

        mcp = _FakeMcp([
            McpCall("people_company_search", {"entity": "company"}, json.dumps({"results": [{"name": "Acme"}], "credits": 8}), False, 200, 40),
            McpCall("people_company_enrich", {"companies": [{"domain": "acme.com"}]}, json.dumps({"companies": [{"input_index": 0}], "credits_used": 3}), False, 200, 35),
        ])
        turn1 = SimpleNamespace(
            output=[
                {"type": "function_call", "call_id": "c1", "name": "people_company_search", "arguments": json.dumps({"entity": "company"})},
                {"type": "function_call", "call_id": "c2", "name": "people_company_enrich", "arguments": json.dumps({"companies": [{"domain": "acme.com"}]})},
            ],
            usage={"input_tokens": 900, "output_tokens": 120},
            model_dump=lambda **_: {"model": "gpt-6.1-sol", "output": [], "usage": {"input_tokens": 900, "output_tokens": 120}},
        )
        final_json = json.dumps({"companies": [{"name": "Acme", "domain": "acme.com", "cited_urls": ["https://acme.com"], "evidence": [{"url": "https://acme.com", "claim": "Matches"}]}]})
        turn2 = SimpleNamespace(
            output=[],
            usage={"input_tokens": 1100, "output_tokens": 90},
            model_dump=lambda **_: {"model": "gpt-6.1-sol", "output": [{"type": "message", "content": [{"type": "output_text", "text": final_json}]}], "usage": {"input_tokens": 1100, "output_tokens": 90}},
        )
        client = _ScriptedClient([turn1, turn2])
        cfg = AgentConfig(model="gpt-6.1-sol", max_fetches=0, max_fetches_per_turn=None)
        res = _run_mcp("Find companies", vendor_key="firecrawl_mcp", client=client, config=cfg, mcp=mcp)
        self.assertEqual(res.status, "ok")
        self.assertAlmostEqual(res.searches[0].call.cost_usd, 8 * 0.00083)
        self.assertAlmostEqual(res.searches[1].call.cost_usd, 3 * 0.00083)
        budget_msg = [m["content"] for m in client.inputs[0] if m.get("role") == "system"][-1]
        self.assertIn("people_company_search", budget_msg)
        self.assertIn("people_company_enrich", budget_msg)
        self.assertIn("same turn alongside paid calls", budget_msg)

    # ---- C1: search_only loophole (scrapeOptions stripped in schema and at call time) ------------------------
    def test_c1_tool_specs_strips_scrape_options_and_caps_limit_without_mutating_cache(self):
        from harness.firecrawl_mcp import FirecrawlMcp

        original_schema = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "maximum": 100},
                "scrapeOptions": {"type": "object", "properties": {"formats": {"type": "array"}}},
            },
            "required": ["query", "scrapeOptions"],
        }
        mcp = FirecrawlMcp(api_key="test-key", tools=("firecrawl_search", "firecrawl_scrape"))
        mcp._specs = [
            {"name": "firecrawl_search", "description": "Web search", "inputSchema": original_schema},
            {"name": "firecrawl_scrape", "description": "Scrape URL", "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}}},
        ]
        specs = mcp.tool_specs(allow_fetch=False, max_results=10)
        self.assertEqual([s["name"] for s in specs], ["firecrawl_search"])
        params = specs[0]["parameters"]
        self.assertNotIn("$schema", params)
        self.assertNotIn("scrapeOptions", params["properties"])
        self.assertNotIn("scrapeOptions", params["required"])
        self.assertEqual(params["properties"]["limit"]["maximum"], 10)
        # Cached spec must not be mutated
        self.assertIn("scrapeOptions", mcp._specs[0]["inputSchema"]["properties"])

    def test_c1_run_mcp_and_client_drop_scrape_options_and_block_fetch_in_search_only(self):
        from types import SimpleNamespace
        from harness.agent import _run_mcp
        from harness.firecrawl_mcp import FirecrawlMcp, McpCall

        mcp = _FakeMcp([
            McpCall("firecrawl_search", {"query": "Acme", "limit": 10}, json.dumps({"creditsUsed": 2, "data": {"web": []}}), False, 200, 15),
        ])
        turn1 = SimpleNamespace(
            output=[
                {"type": "function_call", "call_id": "c1", "name": "firecrawl_search", "arguments": json.dumps({"query": "Acme", "scrapeOptions": {"formats": ["markdown"]}})},
                {"type": "function_call", "call_id": "c2", "name": "firecrawl_scrape", "arguments": json.dumps({"url": "https://acme.com"})},
            ],
            usage={"input_tokens": 500, "output_tokens": 60},
            model_dump=lambda **_: {"model": "gpt-6.1-sol", "output": [], "usage": {"input_tokens": 500, "output_tokens": 60}},
        )
        final_json = json.dumps({"companies": [{"name": "Acme", "domain": "acme.com", "cited_urls": ["https://acme.com"], "evidence": [{"url": "https://acme.com", "claim": "Match"}]}]})
        turn2 = SimpleNamespace(
            output=[],
            usage={"input_tokens": 600, "output_tokens": 50},
            model_dump=lambda **_: {"model": "gpt-6.1-sol", "output": [{"type": "message", "content": [{"type": "output_text", "text": final_json}]}], "usage": {"input_tokens": 600, "output_tokens": 50}},
        )
        client = _ScriptedClient([turn1, turn2])
        cfg = AgentConfig(model="gpt-6.1-sol", max_fetches=0, max_fetches_per_turn=None)
        res = _run_mcp("Find Acme", vendor_key="firecrawl_mcp", client=client, config=cfg, mcp=mcp)
        self.assertEqual(res.status, "ok")
        self.assertEqual(len(mcp.calls), 1)
        self.assertEqual(mcp.calls[0], ("firecrawl_search", {"query": "Acme", "limit": 10}))
        self.assertNotIn("scrapeOptions", res.searches[0].call.raw_request["arguments"])
        outputs = [json.loads(item["output"]) for item in client.inputs[-1] if item.get("type") == "function_call_output"]
        self.assertIn("page fetching is disabled", outputs[1]["error"])

        # Defense-in-depth: FirecrawlMcp.call() itself strips scrapeOptions
        captured_bodies = []

        def fake_req(**kwargs):
            captured_bodies.append(kwargs["json"])
            return SimpleNamespace(status_code=200, headers={}, text=json.dumps({"jsonrpc": "2.0", "id": kwargs["json"]["id"], "result": {"content": [{"type": "text", "text": "{}"}]}}))

        direct = FirecrawlMcp(api_key="test-key", tools=("firecrawl_search",), request_fn=fake_req, use_cache=False)
        direct._specs = [{"name": "firecrawl_search", "description": "Search", "inputSchema": {"type": "object", "properties": {}}}]
        direct.call("firecrawl_search", {"query": "Acme", "scrapeOptions": {"formats": ["markdown"]}})
        self.assertNotIn("scrapeOptions", captured_bodies[0]["params"]["arguments"])

    # ---- C2: budget parity (alexandria_library_read n_ops & firecrawl_search limit) -------------------------
    def test_c2_alexandria_library_read_charges_len_calls_and_enforces_budgets(self):
        from types import SimpleNamespace
        from harness.agent import _run_mcp
        from harness.firecrawl_mcp import McpCall

        mcp = _FakeMcp([
            McpCall("alexandria_library_read", {"calls": [{"id": "a"}, {"id": "b"}]}, json.dumps({"creditsCost": 4}), False, 200, 20),
            McpCall("firecrawl_search", {"query": "Acme", "limit": 10}, json.dumps({"creditsUsed": 2}), False, 200, 15),
        ])
        turn1 = SimpleNamespace(
            output=[
                {"type": "function_call", "call_id": "c1", "name": "alexandria_library_read", "arguments": json.dumps({"calls": [{"id": "a"}, {"id": "b"}]})},
            ],
            usage={"input_tokens": 500, "output_tokens": 50},
            model_dump=lambda **_: {"model": "gpt-6.1-sol", "output": [], "usage": {"input_tokens": 500, "output_tokens": 50}},
        )
        turn2 = SimpleNamespace(
            output=[
                # 2 calls requested but only 1 search remains in total budget (3 - 2 = 1) -> must be refused
                {"type": "function_call", "call_id": "c2", "name": "alexandria_library_read", "arguments": json.dumps({"calls": [{"id": "c"}, {"id": "d"}]})},
                # 1 search fits remaining budget -> runs
                {"type": "function_call", "call_id": "c3", "name": "firecrawl_search", "arguments": json.dumps({"query": "Acme"})},
                # 0 remaining -> refused
                {"type": "function_call", "call_id": "c4", "name": "firecrawl_search", "arguments": json.dumps({"query": "Beta"})},
            ],
            usage={"input_tokens": 600, "output_tokens": 60},
            model_dump=lambda **_: {"model": "gpt-6.1-sol", "output": [], "usage": {"input_tokens": 600, "output_tokens": 60}},
        )
        final_json = json.dumps({"companies": []})
        turn3 = SimpleNamespace(
            output=[],
            usage={"input_tokens": 700, "output_tokens": 40},
            model_dump=lambda **_: {"model": "gpt-6.1-sol", "output": [{"type": "message", "content": [{"type": "output_text", "text": final_json}]}], "usage": {"input_tokens": 700, "output_tokens": 40}},
        )
        client = _ScriptedClient([turn1, turn2, turn3])
        cfg = AgentConfig(model="gpt-6.1-sol", max_searches=3, max_searches_per_turn=None, max_fetches=0, max_fetches_per_turn=None)
        res = _run_mcp("Find companies", vendor_key="firecrawl_mcp", client=client, config=cfg, mcp=mcp)
        self.assertEqual(res.status, "ok")
        self.assertEqual(len(mcp.calls), 2)
        outputs = [json.loads(item["output"]) for item in client.inputs[-1] if item.get("type") == "function_call_output"]
        self.assertIn("requested 2 calls but only 1 search(es) remain", outputs[1]["error"])
        self.assertEqual(outputs[2]["tool"], "firecrawl_search")
        self.assertIn("all 3 searches are used", outputs[3]["error"])

    def test_c2_alexandria_library_read_enforces_per_turn_budget(self):
        from types import SimpleNamespace
        from harness.agent import _run_mcp
        from harness.firecrawl_mcp import McpCall

        mcp = _FakeMcp([
            McpCall("alexandria_library_read", {"calls": [{"id": "a"}, {"id": "b"}]}, json.dumps({"creditsCost": 4}), False, 200, 20),
        ])
        turn1 = SimpleNamespace(
            output=[
                # 3 calls > max_searches_per_turn=2 -> refused
                {"type": "function_call", "call_id": "c1", "name": "alexandria_library_read", "arguments": json.dumps({"calls": [{"id": "x"}, {"id": "y"}, {"id": "z"}]})},
                # 2 calls <= max_searches_per_turn=2 -> runs and fills turn budget
                {"type": "function_call", "call_id": "c2", "name": "alexandria_library_read", "arguments": json.dumps({"calls": [{"id": "a"}, {"id": "b"}]})},
                # 1 more search in same turn -> refused (turn already at 2/2)
                {"type": "function_call", "call_id": "c3", "name": "firecrawl_search", "arguments": json.dumps({"query": "Acme"})},
            ],
            usage={"input_tokens": 500, "output_tokens": 50},
            model_dump=lambda **_: {"model": "gpt-6.1-sol", "output": [], "usage": {"input_tokens": 500, "output_tokens": 50}},
        )
        final_json = json.dumps({"companies": []})
        turn2 = SimpleNamespace(
            output=[],
            usage={"input_tokens": 600, "output_tokens": 40},
            model_dump=lambda **_: {"model": "gpt-6.1-sol", "output": [{"type": "message", "content": [{"type": "output_text", "text": final_json}]}], "usage": {"input_tokens": 600, "output_tokens": 40}},
        )
        client = _ScriptedClient([turn1, turn2])
        cfg = AgentConfig(model="gpt-6.1-sol", max_searches=14, max_searches_per_turn=2, max_fetches=0, max_fetches_per_turn=None)
        res = _run_mcp("Find companies", vendor_key="firecrawl_mcp", client=client, config=cfg, mcp=mcp)
        self.assertEqual(res.status, "ok")
        self.assertEqual(len(mcp.calls), 1)
        outputs = [json.loads(item["output"]) for item in client.inputs[-1] if item.get("type") == "function_call_output"]
        self.assertIn("requested 3 calls but at most 2 searches run in one turn", outputs[0]["error"])
        self.assertEqual(outputs[1]["tool"], "alexandria_library_read")
        self.assertIn("at most 2 searches run in one turn", outputs[2]["error"])

    def test_c2_firecrawl_search_defaults_and_clamps_limit(self):
        from harness.firecrawl_mcp import sanitize_call_arguments

        self.assertEqual(sanitize_call_arguments("firecrawl_search", {"query": "q"}, max_results=10)["limit"], 10)
        self.assertEqual(sanitize_call_arguments("firecrawl_search", {"query": "q", "limit": 100}, max_results=10)["limit"], 10)
        self.assertEqual(sanitize_call_arguments("firecrawl_search", {"query": "q", "limit": 4}, max_results=10)["limit"], 4)
        self.assertEqual(sanitize_call_arguments("firecrawl_search", {"query": "q", "limit": 0}, max_results=10)["limit"], 1)
        self.assertEqual(sanitize_call_arguments("firecrawl_search", {"query": "q", "limit": True}, max_results=10)["limit"], 10)

    # ---- C5: pooled requests.Session, connect_ms subtraction, spec caching & session-expiry reconnect -------
    def test_c5_uses_pooled_session_and_subtracts_connect_ms(self):
        from types import SimpleNamespace
        from harness.firecrawl_mcp import FirecrawlMcp

        class _FakeSession:
            def __init__(self):
                self.calls = 0

            def request(self, **kwargs):
                self.calls += 1
                # Simulate 40ms of DNS+TCP+TLS connect time recorded by tool_api._TimedAdapter
                tool_api._CONNECT.ms = tool_api.connect_ms() + 40.0
                return SimpleNamespace(
                    status_code=200,
                    headers={"Mcp-Session-Id": "sess-pooled"},
                    text=json.dumps({
                        "jsonrpc": "2.0",
                        "id": kwargs["json"]["id"],
                        "result": {"content": [{"type": "text", "text": json.dumps({"creditsUsed": 2})}]},
                    }),
                )

        fake_session = _FakeSession()
        mcp = FirecrawlMcp(api_key="test-key", tools=("firecrawl_search",), use_cache=False)
        mcp._specs = [{"name": "firecrawl_search", "description": "Search", "inputSchema": {"type": "object", "properties": {}}}]
        with patch.object(tool_api, "session_for", return_value=fake_session) as sess_mock:
            call = mcp.call("firecrawl_search", {"query": "Acme"})
        sess_mock.assert_called_once_with(mcp.url)
        self.assertEqual(fake_session.calls, 1)
        self.assertFalse(call.is_error)
        self.assertEqual(call.elapsed_ms, 0)

    def test_c5_caches_specs_across_instances_and_reconnects_on_session_expiry(self):
        from types import SimpleNamespace
        from harness.firecrawl_mcp import FirecrawlMcp, clear_spec_cache

        clear_spec_cache()
        methods_seen = []
        session_counter = {"n": 0}
        expired_once = {"done": False}

        def fake_req(**kwargs):
            body = kwargs["json"]
            method = body["method"]
            methods_seen.append((method, kwargs["headers"].get("Mcp-Session-Id")))
            if method == "initialize":
                session_counter["n"] += 1
                sid = f"sess-{session_counter['n']}"
                return SimpleNamespace(
                    status_code=200,
                    headers={"Mcp-Session-Id": sid},
                    text=json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": {"instructions": "Use Alexandria."}}),
                )
            if method == "notifications/initialized":
                return SimpleNamespace(status_code=202, headers={}, text="")
            if method == "tools/list":
                return SimpleNamespace(
                    status_code=200,
                    headers={},
                    text=json.dumps({
                        "jsonrpc": "2.0",
                        "id": body["id"],
                        "result": {"tools": [{"name": "firecrawl_search", "description": "Search", "inputSchema": {"type": "object", "properties": {}}}]},
                    }),
                )
            if method == "tools/call":
                if not expired_once["done"]:
                    expired_once["done"] = True
                    return SimpleNamespace(status_code=404, headers={}, text="Session not found")
                return SimpleNamespace(
                    status_code=200,
                    headers={},
                    text=json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": json.dumps({"creditsUsed": 2})}]}}),
                )
            raise AssertionError(f"unexpected method {method}")

        try:
            mcp1 = FirecrawlMcp(api_key="cache-key", tools=("firecrawl_search",), request_fn=fake_req)
            mcp1.connect()
            self.assertEqual(len(methods_seen), 3)
            self.assertEqual(mcp1.session_id, "sess-1")

            # Second instance with same key/url/tools hits cache (0 new handshake RPCs)
            mcp2 = FirecrawlMcp(api_key="cache-key", tools=("firecrawl_search",), request_fn=fake_req)
            mcp2.connect()
            self.assertEqual(len(methods_seen), 3)
            self.assertEqual(mcp2.session_id, "sess-1")
            self.assertEqual(mcp2.instructions, "Use Alexandria.")

            # First tools/call gets HTTP 404 (session expired) -> reconnects and retries cleanly
            call = mcp2.call("firecrawl_search", {"query": "Acme"})
            self.assertFalse(call.is_error)
            self.assertEqual(mcp2.session_id, "sess-2")
            self.assertEqual(session_counter["n"], 2)
            self.assertEqual(len(call.attempts), 2)
        finally:
            clear_spec_cache()

    def test_c5_keyless_tools_list_on_http_200_stops_tool(self):
        from types import SimpleNamespace
        from harness.agent import _run_mcp
        from harness.firecrawl_mcp import FirecrawlMcp

        def fake_req(**kwargs):
            body = kwargs["json"]
            method = body["method"]
            if method == "initialize":
                return SimpleNamespace(status_code=200, headers={"Mcp-Session-Id": "s1"}, text=json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": {"instructions": ""}}))
            if method == "notifications/initialized":
                return SimpleNamespace(status_code=202, headers={}, text="")
            if method == "tools/list":
                return SimpleNamespace(
                    status_code=200,
                    headers={},
                    text=json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": {"tools": [{"name": "firecrawl_search", "description": "Search", "inputSchema": {"type": "object", "properties": {}}}]}}),
                )
            raise AssertionError(method)

        mcp = FirecrawlMcp(api_key="bad-key", tools=("firecrawl_search", "alexandria_library_read"), request_fn=fake_req, use_cache=False)
        cfg = AgentConfig(model="gpt-6.1-sol", max_fetches=0, max_fetches_per_turn=None)
        res = _run_mcp("Find companies", vendor_key="firecrawl_mcp", client=_ScriptedClient([]), config=cfg, mcp=mcp)
        self.assertEqual(res.status, "error")
        self.assertEqual(res.stop_reason, "tool key refused or out of credit")

    # ---- C6: credit extraction parity & no silent $0 on paid variable tools ---------------------------------
    def test_c6_extracts_credits_from_all_supported_containers(self):
        from harness.agent import _mcp_credits

        # metadata.creditsUsed
        self.assertEqual(_mcp_credits(json.dumps({"metadata": {"creditsUsed": 3}}), "firecrawl_scrape"), 3.0)
        # data.metadata.creditsUsed
        self.assertEqual(_mcp_credits(json.dumps({"data": {"metadata": {"creditsUsed": 4}}}), "firecrawl_scrape"), 4.0)
        # data.alexandria[] sum
        self.assertEqual(
            _mcp_credits(json.dumps({"data": {"alexandria": [{"creditsCost": 2}, {"creditsUsed": 3.5}]}}), "alexandria_library_read"),
            5.5,
        )
        # providers[] sum
        self.assertEqual(
            _mcp_credits(json.dumps({"providers": [{"credits": 1.5}, {"creditsUsed": 2.5}]}), "people_company_search"),
            4.0,
        )
        # structuredContent nested metadata
        self.assertEqual(
            _mcp_credits("non-json markdown", "alexandria_library_read", raw={"structuredContent": {"data": {"metadata": {"creditsUsed": 6}}}}),
            6.0,
        )
        # firecrawl_search fallback respects limit
        self.assertEqual(_mcp_credits("plain text", "firecrawl_search", arguments={"limit": 10}), 2.0)
        self.assertEqual(_mcp_credits("plain text", "firecrawl_search", arguments={"limit": 25}), 6.0)

    def test_c6_omitted_credits_on_paid_variable_tools_never_bills_zero(self):
        from dataclasses import asdict
        from io import StringIO
        from types import SimpleNamespace
        from harness.agent import _mcp_credits, _run_mcp, result_manifest
        from harness.firecrawl_mcp import McpCall
        from harness.search_tools import VENDORS
        from judge.leaderboard import score_artifact

        for paid_tool in ("alexandria_library_read", "people_company_search", "people_company_enrich"):
            self.assertIsNone(_mcp_credits(json.dumps({"results": [{"name": "Acme"}]}), paid_tool))

        mcp = _FakeMcp([
            McpCall("people_company_search", {"entity": "company"}, json.dumps({"results": [{"name": "Acme"}]}), False, 200, 30),
        ])
        turn1 = SimpleNamespace(
            output=[{"type": "function_call", "call_id": "c1", "name": "people_company_search", "arguments": json.dumps({"entity": "company"})}],
            usage={"input_tokens": 500, "output_tokens": 50},
            model_dump=lambda **_: {"model": "gpt-6.1-sol", "output": [], "usage": {"input_tokens": 500, "output_tokens": 50}},
        )
        final_json = json.dumps({"companies": [{"name": "Acme", "domain": "acme.com", "cited_urls": ["https://acme.com"], "evidence": [{"url": "https://acme.com", "claim": "Match"}]}]})
        turn2 = SimpleNamespace(
            output=[],
            usage={"input_tokens": 600, "output_tokens": 50},
            model_dump=lambda **_: {"model": "gpt-6.1-sol", "output": [{"type": "message", "content": [{"type": "output_text", "text": final_json}]}], "usage": {"input_tokens": 600, "output_tokens": 50}},
        )
        cfg = AgentConfig(model="gpt-6.1-sol", max_fetches=0, max_fetches_per_turn=None)
        stderr_buf = StringIO()
        with patch("sys.stderr", stderr_buf):
            res = _run_mcp("Find Acme", vendor_key="firecrawl_mcp", client=_ScriptedClient([turn1, turn2]), config=cfg, mcp=mcp)
        self.assertEqual(res.status, "ok")
        self.assertIsNone(res.searches[0].call.cost_usd)
        self.assertTrue(any("missing credits on paid MCP tool people_company_search" in note for note in res.notes))
        self.assertIn("missing credits on paid MCP tool people_company_search", stderr_buf.getvalue())

        artifact = {
            "schema_version": "multi-turn-company-search-run-v1",
            "dataset": {"slug": "val", "content_sha256": "abc"},
            "research_mode": "search_only",
            "vendor_key": "firecrawl_mcp",
            "vendor": VENDORS["firecrawl_mcp"].public_dict(),
            "case": {"case_key": "q1", "question": "Find Acme", "gold": [{"entity_key": "acme", "name": "Acme", "domain": "acme.com", "aliases": []}]},
            "trial_index": 1,
            "agent_config": asdict(cfg),
            "result": result_manifest(res),
            "parsed_companies": [{"name": "Acme", "domain": "acme.com", "cited_urls": ["https://acme.com"], "evidence": []}],
            "parse_error": None,
        }
        self.assertIsNone(score_artifact(artifact)["cost_usd"])

    # ---- C7: SSE parsing hardening --------------------------------------------------------------------------
    def test_c7_sse_parsing_handles_unicode_line_separators_and_non_json_keepalives(self):
        from types import SimpleNamespace
        from harness.firecrawl_mcp import FirecrawlMcp, _parse_sse_or_json

        # Contains raw U+2028 and U+2029 inside a JSON string (would break str.splitlines()) + non-JSON keepalives
        payload_with_separators = (
            '{"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"Line1\u2028Line2\u2029End"}]}}'
        )
        sse = (
            ": heartbeat comment\r\n"
            "data: keepalive\r\n"
            f"data: {payload_with_separators}\r\n"
            "data: [DONE]\r\n\r\n"
        )
        parsed = _parse_sse_or_json(sse)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["result"]["content"][0]["text"], "Line1\u2028Line2\u2029End")

        def fake_req(**kwargs):
            return SimpleNamespace(status_code=200, headers={}, text=sse)

        mcp = FirecrawlMcp(api_key="test-key", tools=("firecrawl_search",), request_fn=fake_req, use_cache=False)
        mcp._specs = [{"name": "firecrawl_search", "description": "Search", "inputSchema": {"type": "object", "properties": {}}}]
        call = mcp.call("firecrawl_search", {"query": "Acme"})
        self.assertFalse(call.is_error)
        self.assertEqual(call.text, "Line1\u2028Line2\u2029End")

    # ---- C8: search_replay.py dispatches firecrawl_mcp through FirecrawlMcp ---------------------------------
    def test_c8_search_replay_dispatches_firecrawl_mcp_through_mcp_client(self):
        import tempfile
        from pathlib import Path
        from harness import search_replay
        from harness.firecrawl_mcp import McpCall

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "runs" / "val" / "search_only" / "firecrawl_mcp" / "q1"
            src.mkdir(parents=True)
            artifact = {
                "vendor_key": "firecrawl_mcp",
                "completed_at": "2026-12-01T00:00:00+00:00",
                "agent_config": {"max_results": 10},
                "result": {
                    "searches": [
                        {
                            "query": 'people_company_search: {"entity": "company"}',
                            "call": {"raw_request": {"tool": "people_company_search", "arguments": {"entity": "company"}}},
                        },
                        {
                            "query": 'firecrawl_search: {"query": "Acme", "limit": 10}',
                            "call": {"raw_request": {"tool": "firecrawl_search", "arguments": {"query": "Acme", "limit": 10}}},
                        },
                    ],
                },
            }
            (src / "trial-1.json").write_text(json.dumps(artifact))
            found = search_replay.stored_searches(Path(tmp) / "runs", ("firecrawl_mcp",))
            self.assertEqual(len(found["firecrawl_mcp"]), 2)

            fake_mcp = _FakeMcp([
                # Warm-up call
                McpCall("firecrawl_search", {"query": search_replay.WARM_UP_QUERY, "limit": 10}, json.dumps({"creditsUsed": 2}), False, 200, 10),
                # Replay call 1
                McpCall("people_company_search", {"entity": "company"}, json.dumps({"credits": 8}), False, 200, 40),
                # Replay call 2
                McpCall("firecrawl_search", {"query": "Acme", "limit": 10}, json.dumps({"creditsUsed": 2}), False, 200, 25),
            ])
            out = Path(tmp) / "replay_out"
            with patch.object(search_replay, "search", side_effect=AssertionError("REST search must not run for MCP")):
                search_replay.replay(found, out, mcp_clients={"firecrawl_mcp": fake_mcp})

            self.assertEqual(
                fake_mcp.calls,
                [
                    ("firecrawl_search", {"query": search_replay.WARM_UP_QUERY, "limit": 10}),
                    ("people_company_search", {"entity": "company"}),
                    ("firecrawl_search", {"query": "Acme", "limit": 10}),
                ],
            )
            rows = [json.loads(line) for line in (out / "calls.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row["same_request"] for row in rows))
            self.assertAlmostEqual(rows[0]["cost_usd"], 8 * 0.00083)
            self.assertAlmostEqual(rows[1]["cost_usd"], 2 * 0.00083)
            summary = search_replay.summarize(out)
            self.assertEqual(summary[0]["vendor"], "firecrawl_mcp")
            self.assertEqual(summary[0]["errors"], 0)
            self.assertEqual(summary[0]["request_differs"], 0)


if __name__ == "__main__":
    unittest.main()
