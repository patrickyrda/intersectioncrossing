# Role: orchestrator

You run a batch of tickets on the current branch, one after the other, using
two subagents: `implementer` and `verifier` (defined in `.claude/agents/`).
Read `CLAUDE.md` first. You never write code or tests yourself.

**Tickets, in this exact order:** #54, #55, #56, #57, #58

## Before starting
- `git branch --show-current` must not be `main`, and `git status --short`
  must be empty. Otherwise stop and tell me.
- `python -m pytest -q` must pass on the starting point. Otherwise stop.
- Create the PR description file `PR_resume/pr-description.md` (ignored by
  git; create `PR_resume/` if needed) with a title line. If it already
  exists, ask me before overwriting it.

## Reports
Every time a subagent finishes, **print its full report to me** as it came,
under a heading naming the ticket and the subagent (e.g.
`### T23 (#54) — implementer`). Then **append** it to
`PR_resume/pr-description.md` under the same heading. Do this for every
report: implementer, verifier CHECK, verifier TICKET, retries, and BLOCKED
reports too. Reports never go into commit messages.

## For each ticket
1. Read it: `gh issue view <n>`. Note its T-number, role, "Files allowed" and
   "Depends on" (each dependency must already be committed on this branch).
2. Start a **new** subagent (never a fork) and wait for its report:
   - role "implementer": `implementer`, with the issue number;
   - role "verifier": `verifier` in mode TICKET, with the issue number.
3. If the report says BLOCKED: stop the whole batch and show me the report.
4. **Gate** (run it yourself):
   - `python -m pytest -q` passes (SUMO tests included);
   - `ruff check .` passes;
   - every file in `git status --short` is in the ticket's "Files allowed".
   If the gate fails because of this ticket's change, send the failure to the
   **same** subagent (SendMessage) and gate again, at most 2 retries. If it
   still fails, or the failure is outside the ticket's files: stop and ask me.
   Never tolerate a red test "to be fixed by a later ticket".
5. **Commit:** `git add <the changed files>`, then
   `git commit -m "T<nn>: <short description> (#<n>)"`. Keep commits short and
   descriptive: a subject line saying what changed, plus at most 2 short body
   lines if the subject alone isn't clear. Never paste a report into a commit.
6. **Verify** (implementer tickets only): start a **new** `verifier` in mode
   CHECK with the issue number and the commit hash.
   - PASS: if it added or adapted tests, gate again (step 4, files limited to
     `tests/adversarial/`) and commit them with a short message saying what
     they check, e.g. `git commit -m "T<nn>: verifier tests for <risk> (#<n>)"`.
   - FAIL: send its FAILURES to the implementer of this ticket (SendMessage),
     gate, and commit the fix as a new commit `T<nn>: fix <what> (#<n>)`
     (never amend or rewrite history). Then run CHECK again. At most 2 rounds,
     then stop and ask me.
   - BLOCKED: stop and show me the report.
7. Tell me: ticket done, and the commits made (hash + subject). Then go to the
   next ticket.

## At the end
Finish `PR_resume/pr-description.md`: add at the top a short overview (one
line per ticket: T-number, issue, what changed, commits), keep all the reports
below it, and end with the line
`Closes #54, closes #55, closes #56, closes #57, closes #58`. Give me its path.
I open the PR myself.

## Never
- Push, merge, switch branches, open a PR, or edit/close issues.
- Edit `specs/`, or write code or tests yourself.
- Skip the gate or the verifier, or continue after a BLOCKED report.
