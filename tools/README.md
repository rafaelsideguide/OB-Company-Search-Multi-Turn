# tools

One `<tool>.yaml` file per search tool. Keeping each tool in its own file makes it easy to compare setups and open pull requests without merge conflicts.

Each file lists the tool's setups. A setup names the search endpoint and its settings, the API key it needs, how pages are fetched, and its list price per search and per page fetch.

A setup with `native_fetch: true` reads pages through the tool's own fetch API. A setup with `custom_fetch: true` has no fetch API, so pages come from the shared fetcher in `harness/custom_fetch.py` at no charge.

A setup with `site_operator_policy` moves `site:` filters out of the agent's query into the tool's own domain filter, for Parallel, whose docs ask for that. Every other tool gets `site:` in the query as the agent wrote it.

Parallel's search takes a research objective alongside keyword queries, so its adapter sets `OBJECTIVE_SEARCH = True`: on its setups the agent's `web_search` asks for an `objective` and a short `search_query` (sent as `objective` and `search_queries`), and `web_fetch` asks for an `objective` sent to `/v1/extract`. If the agent leaves an objective empty, the query (search) or the question (fetch) is sent instead and the call is listed in the run's `objective_fallbacks`.

A setup with `mcp: true` in `request_config` (Firecrawl's `firecrawl_mcp`) hands the agent the tool's hosted MCP tools (`tools:` in the setup; web search, page scrape, Alexandria library search and read) in place of `web_search` and `web_fetch`, and the agent picks which to call. Each data call (`firecrawl_search`, `alexandria_library_read`) is charged as one search against the search budget at the setup's search price, each `firecrawl_scrape` as one fetch at the fetch price and only when the mode allows fetches, and `alexandria_library_search` (catalogue browsing, no data) is free but capped at the search budget per run. Search records store the tool name and its JSON arguments as the query.

`none.yaml` is the baseline: the same agent and model with no search and no fetch (`web_search: false`), run beside the tools so the board shows how much each one adds.

To add or update a tool: edit `tools/<tool>.yaml`, run the offline tests, and open a pull request. A new search API also needs an adapter in `harness/adapters/`.
