# Agent prompts

Used by the agent loop (`scripts/`). Each role runs as a separate `claude -p`
process with a fresh context, so the verifier never sees the implementer's
reasoning. The loop replaces the placeholders before sending a prompt.

| Placeholder | Filled with |
|---|---|
| `{{ISSUE_NUMBER}}` | the GitHub issue number |
| `{{ISSUE_TITLE}}` | its title, e.g. `[T01] Encoding and decode` |
| `{{ISSUE_BODY}}` | its full text (goal, spec, acceptance criteria, files allowed...) |
| `{{BASE}}` | the branch to compare with, normally `main` |
| `{{WALKTHROUGH}}` | the tutor's file, named after the ticket, e.g. `learning/T02-encode-and-decode-passing-orders.md` |
| `{{FEEDBACK}}` | implementer: what went wrong in its last attempt (verifier report, test output...); tutor: its last final message if the walkthrough was missing; otherwise `none` |

| Prompt | Role | May write |
|---|---|---|
| `implement.md` | writes the code and its tests | the files listed in the ticket |
| `verify.md` | tries to break the code and gives the verdict | `tests/adversarial/` only |
| `tutor.md` | writes a short walkthrough (description, diagram, simulation) | `learning/` only; runs its simulation script from `learning/scratch/` (ignored by git) |

The "May write" column is enforced by the loop with `--allowedTools`,
not only by these prompts.
