# mini-harness

A minimal, readable agent harness for LLMs — the infrastructure layer that turns a chat model into an autonomous agent.

> "If you're not the model, you're the harness." — Vivek Trivedy, LangChain

This project is a ~600-line educational implementation of the core components every production agent harness needs: orchestration loop, tool registry, memory, context compaction, and trajectory logging. Built against the [Moonshot Kimi K2.5](https://platform.moonshot.ai) API.

## Why this exists

In 2026 the "agent harness" emerged as the named software layer between an LLM and the outside world. Production systems like Claude Code, Cursor Composer, and Kimi-Researcher all converge on a similar architecture, but most open-source examples either over-abstract (LangChain) or under-deliver (toy ReAct demos).

`mini-harness` aims for the middle: small enough to read in one sitting, complete enough that every component maps to something a production harness actually does.

## What's inside

```
harness/
├── loop.py         # ReAct/TAO orchestration loop
├── llm.py          # LLM client (Kimi K2.5 / OpenAI-compatible)
├── memory.py       # Short-term + long-term memory with compaction
├── registry.py     # Tool registration & schema generation
├── trajectory.py   # Structured JSONL trace for debugging & RL
└── tools/
    ├── bash.py        # Sandboxed shell execution
    ├── file_ops.py    # read_file / write_file / list_dir
    └── web_search.py  # Brave Search wrapper
```

Each module is < 150 lines. Read top to bottom.

## Core ideas (interview-ready)

1. **The loop is dumb, the model is smart.** The harness implements a `while not done` that assembles context → calls model → parses tool calls → executes → feeds results back. All "intelligence" is in the model's tool selection.

2. **Tool-call native, not regex parsing.** Uses OpenAI-style structured `tool_calls`, not legacy "Action: foo\nInput: bar" string parsing.

3. **Context compaction at threshold.** When trajectory exceeds N tokens, the harness summarizes early turns and keeps recent ones verbatim — directly inspired by Claude Code's compaction strategy.

4. **Trajectory as first-class output.** Every step appends to a JSONL file. This is what you'd feed to RL training (cf. Kimi-Researcher's end-to-end agentic RL).

5. **Memory has tiers.** A lightweight `MEMORY.md` index always loaded; detailed entries on demand. Mirrors Claude Code's three-tier memory hierarchy.

## Quick start

```bash
# Install
pip install -r requirements.txt

# Configure
export MOONSHOT_API_KEY="sk-..."
# optional: export BRAVE_API_KEY="..." to enable web_search

# Run an example task
python -m examples.run "Find the latest Kimi K2.6 release notes and summarize the 3 biggest changes."
```

## Example trace

```
[step 1] think: I need to search for K2.6 release notes first.
[step 1] tool:  web_search(query="Kimi K2.6 release notes")
[step 1] obs:   [3 results returned]
[step 2] think: The MarkTechPost article has the most detail.
[step 2] tool:  web_search(query="Kimi K2.6 long-horizon coding agent swarm")
[step 2] obs:   [5 results returned]
[step 3] think: I have enough information. Final answer:
[step 3] finish: Kimi K2.6 introduces: (1) 300 sub-agent orchestration, ...
```

Full structured trace lands in `traces/{run_id}.jsonl` for inspection.

## What this is NOT

- Not production-ready (no retry/backoff, no rate limiting, no auth)
- Not a framework — clone and modify, don't `pip install`
- No multi-agent orchestration (yet — see roadmap)

## Roadmap

- [ ] Sub-agent dispatch with isolated context (Kimi K2.5 Agent Swarm style)
- [ ] MCP tool protocol support
- [ ] Trajectory replay for RL post-training
- [ ] Cost & token budget enforcement

## License

MIT
