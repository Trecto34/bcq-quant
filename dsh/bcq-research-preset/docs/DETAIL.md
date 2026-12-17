# BCQ research

A preset for quantization research on **BCQ** (the BC-250 weight format and its
quantizer, `bcq-quant`) and **PreonStar** (`p36`, the C99 + Vulkan runtime that
loads it), built on the shipped `ptc` preset and wired to **BRIDO** shared
memory.

## What it changes over `ptc`

- **Persona**: a quantization-research agent that knows both repositories,
  follows `ROADMAP.md`'s step gate protocol (`PLAN.md` / `OUTPUT.md` /
  `DECISION.md` + `ledger.jsonl`), never reports an unmeasured number, and
  treats docs and code disagreements as findings to report.
- **Workflow orchestration enabled**: `workflow-ptc` and `tool-workflow` are
  active (they are disabled in `ptc`), so independent experiments can fan out
  across subagents.
- **Skills**: the filesystem skill provider is mounted so skills installed in
  the profile are loadable.
- **Tool executor**: `@deepseek-ai/dsh-tool-executor-ptc`, so tools run through
  the PTC runtime (`run_code`) instead of one native call at a time.

## BRIDO

The preset does not declare its own BRIDO rows. This profile already mounts
`brido-mcp` and `brido-hooks` at Host scope, so every preset session gets:

- the `mcp__brido__brido_memory` tool (`recall`, `zoom`, `list`, `tag`, `write`,
  `handoff`, `recent`, `status`), and
- the lifecycle hooks: recall for the prompt at the start of a turn, and the
  turn's prompt/reply recorded at the end.

The persona tells the agent to use them: `recall` before a task, `zoom` to read
the context behind a hit, `write` with tags once a result is settled. Declaring
the rows again inside the preset would start a second kernel per session and
record each turn twice.

## Intended use

Research sessions in a `bcq-quant` worktree (for example
`.worktrees/bcq-research`) where the PreonStar runtime is at `/home/server/q36`
when that path exists, and read from GitHub otherwise.
