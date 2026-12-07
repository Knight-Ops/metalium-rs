---
name: scryer
description: >-
  Code intelligence for Rust, Python and TypeScript through the Scryer MCP server or CLI:
  search symbols by concept, inspect a named symbol (definition, callers, references, ADRs),
  locate definitions and usages, outline files and dependency crates, trace call chains and
  assess the blast radius of a change. Load this whenever you explore, navigate or search
  code, read a stack trace or diff, look up a type or dependency, or prepare to edit code,
  before grepping or reading whole files.
---

# Scryer Code Intelligence Playbook

Scryer indexes this repository with Tree-sitter. Answers come from parsed code with exact line spans, so prefer it to grep and to reading whole files.

## Which Tool? (Decision Tree)

- **Don't know the name** ("where is the retry/backoff logic?") → `search_symbols` (`like_symbol` finds code similar to a known symbol).
- **Know the name**, workspace or dependency (`ingest_batch`, `tokio::sync::Mutex`) → `inspect_symbol`: definition, signature, docstring, source snippet, 1-hop callers/callees (or a type's public API), reference count and related ADRs in one call. Pass `symbols: [..]` (up to 5) for one section each. Ambiguous names return candidates; pass `file_path` or a qualified name.
- **Know a location** (file + line, e.g. from a stack trace or diff) → `resolve_definition` to jump to what a reference points at, `get_enclosing_scope` for the function or type containing a line (it returns the function's code and doc summary; pass `lines: [..]` or `at: ["path:line", ..]`, up to 25 across files, for one answer per containing symbol, so a list of grep hits is one call).
- **Need file or crate structure** → `get_file_outline` (declarations with line spans, no bodies) / `get_crate_outline` (a dependency's modules and core types).
- **Before changing something** → `calculate_blast_radius` (what depends on it) + `query_adrs` (decisions and invariants that govern it).

Go deeper only when a summary isn't enough: `find_references` (every usage), `trace_call_hierarchy` (multi-hop callers/callees), `get_type_contract` (a type's full fields, variants and methods). `inspect_symbol`'s `see_also` names the right one, and gives the exact line range of any body it didn't show.

## Working Rules

- **Read only what you need**: after `inspect_symbol` or `get_file_outline`, read the specific line range you need rather than the whole file.
- **Don't grep for symbols**: definitions, callers and references come from parsed code, so they don't match comments or string literals the way grep does. "Who calls X?" is `find_references` with the default `callers` view (each caller once, with its line); don't grep and then look each hit up.
- **Verify contracts**: don't guess struct fields, enum variants or signatures; check them with `inspect_symbol` or `get_type_contract`.
- **Grep is still right for** string literals, log and error messages, comments, environment variables, non-code files (Markdown, JSON, YAML, TOML, Dockerfiles), or when the index doesn't resolve a symbol.
- **Read `notes` and `see_also`**: an empty result with a `notes` entry means the name or path didn't match (try `search_symbols`), not that nothing uses it. `see_also` names the next call to make.
- **Trust `complete`**: a list marked `complete` (a `find_references` answer for Rust code) is exhaustive over the indexed files, so don't re-grep it unless a `CAVEAT` line applies (for example files that failed to parse). `complete: false` with `next_offset` means the list was cut: call again with that offset, or use `view: "files"`.
- **Known blind spots**: code behind `cfg` is indexed whether or not it compiles; calls through trait objects and closures resolve by name (`via: name`); build-script output is not indexed; languages other than Rust, Python and TypeScript are not indexed.
- **Conventions**: lines are 1-based, columns 0-based. `file_path` is project-relative or absolute and must lie inside a registered project. Tools act on the session's project, which comes from the working directory; switch with `switch_active_project` (`list_projects` shows them) or start the server with `--project`.
- **Fresh and partial answers**: the index follows your edits: a tool refreshes the files its answer names before it replies (the header says `index: fresh` or `refreshed N files`), and the first call in a new checkout waits while the project is indexed. An answer that says `INDEXING 62%` or `STALE` is partial (the index is still being built, or a file it names is waiting for a re-index): retry in a few seconds instead of concluding nothing was found. `index_workspace` (`scryer index`) is only for forcing a full re-index.

## Invoking the Tools

### 1. Direct MCP tools (Codex, Cursor, Claude Code, Windsurf)
Call them by name:
- `search_symbols(query: "retry backoff")`
- `inspect_symbol(symbol: "MySymbol")`
- `get_file_outline(file_path: "src/main.rs")`
- `resolve_definition(file_path: "src/main.rs", line: 42, col: 10)`
- `calculate_blast_radius(symbol: "MySymbol")`

### 2. MCP gateway (Google Antigravity / Gemini CLI)
Tools are lazy-loaded; dispatch every call through `call_mcp_tool`:
```json
call_mcp_tool(
  ServerName: "Scryer",
  ToolName: "inspect_symbol",
  Arguments: { "symbol": "MySymbol" }
)
```

### 3. CLI (terminal, or no MCP available)
```bash
scryer --help                      # all tools and flags
scryer inspect-symbol --help

# Short verbs; output is compact text (a header line, then one line per item). `--json` for JSON.
scryer callers X                   # who calls X, each caller once, with its line
scryer refs X                      # every usage site of X
scryer files X                     # the files that use X
scryer def X                       # definition, code, callers, ADRs
scryer outline FILE                # declarations of a file
scryer at FILE:LINE                # the function or type containing that line
scryer find retry backoff          # symbols by concept words

scryer search-symbols "retry backoff" --kinds fn
scryer inspect-symbol MySymbol
scryer inspect-symbol new --file-path src/config.rs
scryer get-file-outline src/main.rs
scryer get-file-outline --file-path src/main.rs --compact
scryer resolve-definition src/main.rs 42 10
scryer get-type-contract MyType
scryer find-references MySymbol
scryer trace-call-hierarchy my_func --direction inbound
scryer calculate-blast-radius MySymbol
scryer query-adrs "storage tenancy"
scryer list-projects
```
Subcommands take kebab-case or snake_case names; put boolean flags such as `--compact` last, or write `--compact=true`.

## Tools at a Glance

- **Discover**: `search_symbols`, `get_file_outline`, `get_crate_outline`
- **Understand**: `inspect_symbol`, `get_type_contract`
- **Navigate by location**: `resolve_definition`, `get_enclosing_scope`
- **Deep dive / impact**: `find_references` (`scope_level: "dependencies"` for usages of external crate symbols; `Type::method` or `Class.method` picks one definition of a shared name), `trace_call_hierarchy` (up to depth 5), `calculate_blast_radius`
- **Decisions**: `query_adrs` (ranked by text match and `affected_paths`, explained in `match_reasons`), `record_adr`, `delete_adr`
- **Projects and index**: `list_projects`, `switch_active_project`, `index_workspace` (`scryer index`), `get_indexing_status` (`scryer status`; `project: "0"` or `"dependencies"` for the shared Cargo dependency cache; reports counts, languages and `problems`: files that failed to parse or have syntax errors, files over the size cap, and dependencies that could not be indexed. `scryer doctor` prints the same report), `delete_project` (`scryer delete`; removes index data only), `get_token_savings_metrics`

## Session Options & Tool Profiles

- `scryer serve --project <slug|id|path>`: the project active at session start (`SCRYER_PROJECT`). `--max-tokens N`: default response budget (`SCRYER_MAX_TOKENS`).
- `scryer serve --tools core`: list only `search_symbols`, `inspect_symbol`, `find_references`, `get_file_outline`, `get_enclosing_scope` and `calculate_blast_radius` (`SCRYER_TOOLS`; default `full`). Every tool stays callable by name, and the rest are `scryer <command>`. Use it for clients that don't defer tool definitions.
- Claude Code defers MCP tools behind `ToolSearch`, and deferred tools are mostly never used. The core six carry `anthropic/alwaysLoad`, so they load up front while the others stay deferred (`--always-load none` turns that off). Older Claude Code versions ignore it: set `"alwaysLoad": true` for the server in `.mcp.json`, which loads every tool.

## Payload Budgets & Selective Querying

Responses are sized to the tool: about 1,000 tokens, 1,500 for `find_references` and `search_symbols`, 2,000 for `get_file_outline` (a batched `get_enclosing_scope` or `inspect_symbol` scales with its size). Lists give up whole items, never part of one: a cut list says `complete: false`, `next_offset` and the exact next call. Prefer narrower queries; `no_truncate: true` or `max_tokens: N` lifts the cap on any tool (most don't list them in their schema), and `scryer serve --max-tokens N` changes the default for a session. List tools also take `format: "text"` (a header line with counts, `complete` or `TRUNCATED`, and index state, then one line per item); `scryer serve --format text` makes it the session default.
- `inspect_symbol`: `include` (e.g. `["snippet"]`), `snippet_lines`, `limit` (callers/callees shown), `file_path`, `symbols` (up to 5 names, one section each). An oversized snippet is shortened to fit, with `snippet_remaining` naming the rest.
- `get_file_outline`: `query`, `kinds` (e.g. `["fn"]`, `["struct"]`; `function`/`method`/`class` aliases work), `start_line`/`end_line`, `compact: true`, `offset`/`limit`. Each declaration has a one-sentence doc summary (the whole comment with `max_tokens`). Over budget it sheds doc summaries, then parameter lists, then repeated fields (listed in `shed`) before paging.
- `get_enclosing_scope`: `line`, `lines` (up to 25 in one file) or `at` (up to 25 `path:line` entries across files, as `grep -n` prints them), grouped by containing symbol, each line with its source text; a single line also returns about 40 lines of the function, its doc summary and the innermost block or closure named by its parent.
- `find_references`: `view` (`callers` distinct enclosing functions with a count, the default for a function; `files` distinct files with counts, the default for `role: import`; `sites` every usage with its source line), `file_filter`, `role` (`call`, `type_annotation`, `import`, `reexport`, `read`, `write`, `value`: a function passed or stored without being called), `via` (how the reference was tied to its target: `exact` through a path, import, `self` or the file's own scopes to the only match; `name` by name alone, e.g. a method on a receiver whose type is unknown, so it may be another symbol of the same name; `macro` found inside a macro invocation), `scope_level` (`project`, `workspace_all`, `file`, `dependencies`), `offset`/`limit` (default 40). When several used definitions share the name, the answer lists the definitions with usage counts: pass `file_path` or a qualified name (`Type::method`) to pick one. `calculate_blast_radius` and `trace_call_hierarchy` do the same.
- `search_symbols`: `kinds`, `file_filter`, `scope_level` (`project`, `dependencies`), `crate_name`, `compact: true`, `offset`/`limit` (default 8). Each hit has its signature and a doc summary; a `query` also returns the best hit's first lines, and `confident: true` means it is far ahead of the rest.
- `get_crate_outline`: `module_path`, `version`. `trace_call_hierarchy`: `direction` (`outbound` callees, `inbound` callers), `file_path` (picks one of several same-named definitions), `file_filter`, `limit`.
- `calculate_blast_radius`: `include_symbols: false` (affected files only), `limit`. `query_adrs`: `status`, `compact: true`, `offset`/`limit`.

## Navigation & Editing Workflows

### 0. Understand a Named Symbol in One Call
Instead of grepping for a definition and reading the whole file:
1. Run `inspect_symbol`:
   ```json
   call_mcp_tool(
     ServerName: "Scryer",
     ToolName: "inspect_symbol",
     Arguments: {
       "symbol": "MySymbol"
     }
   )
   ```
2. You get the definition (kind, file, line span, signature, docstring), a source snippet, 1-hop callers/callees, a reference count and related ADRs.
3. If `snippet_truncated` is true, read exactly `snippet_remaining` (`file_path`, `start_line`-`end_line`) for the rest of the body.
4. If the result is `ambiguous`, repeat with `file_path` or a qualified name from `candidates`.

### 1. Work Outside-In: Locate Functions, Types, or Methods to Edit
Avoid loading entire files to locate code.
1. Run `get_file_outline`:
   ```json
   call_mcp_tool(
     ServerName: "Scryer",
     ToolName: "get_file_outline",
     Arguments: {
       "file_path": "path/to/file.rs",
       "query": "target_symbol_or_function_name"
     }
   )
   ```
2. Note the exact `start_line` and `end_line` returned in the `OutlineSymbol`.
3. Call `view_file` targeting **only** that exact slice `[start_line, end_line]` to obtain the verbatim code required for `replace_file_content`.

If you don't know the name of the code you need, find candidates first with `search_symbols`:
```json
call_mcp_tool(
  ServerName: "Scryer",
  ToolName: "search_symbols",
  Arguments: {
    "query": "retry backoff",
    "kinds": ["fn"]
  }
)
```

### 2. Inspecting Data Structures & Interfaces
Before reading an entire file to understand a struct, enum, or trait:
1. Run `get_type_contract`:
   ```json
   call_mcp_tool(
     ServerName: "Scryer",
     ToolName: "get_type_contract",
     Arguments: {
       "type_name": "MyStruct"
     }
   )
   ```
2. Inspect fields, variants, and trait methods without loading implementation bodies into context.

### 3. Finding Usages & Call Sites (Blast Radius)
Before renaming, modifying signatures, or deleting symbols:
1. Run `find_references`:
   ```json
   call_mcp_tool(
     ServerName: "Scryer",
     ToolName: "find_references",
     Arguments: {
       "symbol": "MySymbol",
       "scope_level": "project"
     }
   )
   ```
2. To see caller chains up to 5 levels deep:
   Run `trace_call_hierarchy` with `direction: "inbound"`.
3. To see every indexed dependent (symbols and files), run `calculate_blast_radius`, and check governing decisions with `query_adrs`.
