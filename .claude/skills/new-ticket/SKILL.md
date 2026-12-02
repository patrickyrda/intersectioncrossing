---
name: new-ticket
description: Draft a GitHub issue (agent task) in the project's ticket format from a one-sentence idea, show it for approval, then create it. Only the user triggers it.
disable-model-invocation: true
argument-hint: "[task idea in one sentence]"
allowed-tools: Read Grep Glob Bash(gh issue list *) Bash(gh issue view *)
---

# New ticket

Turn this idea into one ticket for the agent loop: $ARGUMENTS
If no idea was given, ask for one in a single sentence.

## 1. Gather context
- Read `specs/README.md` (the index of specs) first, then the relevant spec
  section, and the existing modules in `src/aim/` and `tests/`.
- Run `gh issue list --state all --limit 50` to find the next T-number, possible
  duplicates, and the tickets this one depends on.

## 2. Check the size
One ticket = one agent run: one module (or a few related functions) plus its
tests, ideally 3 files or fewer. If the idea is bigger, propose splitting it into
several tickets, in order, with their dependencies, and draft only the first one.

## 3. Draft it in the template format (`.github/ISSUE_TEMPLATE/agent-task.md`)
- **Title:** `[Tnn] Verb + object`, e.g. `[T01] Encoding and decode`.
- **Goal:** one or two sentences: what must exist after this ticket.
- **Spec:** the exact section, e.g. `specs/encoding.md#decode`. If no spec covers
  the task, write `MISSING` and warn the user: the spec must be written before the
  ticket is marked `agent-ready`.
- **Acceptance criteria:** each one starts with `Test:` and is checkable by pytest
  with a concrete input and expected output.
  - Good: `Test: decode("LRL", cars) returns L1, R1, L2`
  - Bad: `Test: decode works correctly`
  - Include at least one edge case and the domain rules from CLAUDE.md that apply
    (no overtaking, label counts kept...).
  - Always end with `` `pytest` passes `` and `` `ruff check .` passes ``.
- **Files allowed:** exact paths, one per line, nothing else on the line (put any
  note in the Goal), e.g. `- src/aim/encoding.py`. The loop turns each line into
  a write permission for the implementer.
- **Out of scope:** what the agent must not do yet.
- **Depends on:** `#<issue>` or `none`.

## 4. Get approval
Show the full draft and ask for changes. Never create the issue before the user
explicitly approves it.

## 5. Create it
Without any label:
```bash
gh issue create --title "[Tnn] ..." --body-file - <<'BODY'
<the approved body>
BODY
```
Then give the issue URL and remind the user to add the `agent-ready` label
themselves when they want the loop to take it.
