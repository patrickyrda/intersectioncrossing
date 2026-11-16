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
| `{{FEEDBACK}}` | implementer only: the verifier's last verdict, or `none` |

| Prompt | Role | May write |
|---|---|---|
| `implement.md` | writes the code and its tests | the files listed in the ticket |
| `verify.md` | tries to break the code and gives the verdict | `tests/adversarial/` only |
| `tutor.md` | writes a short walkthrough (description, diagram, simulation) | `learning/` only (and may run `python -c`) |

The "May write" column is enforced by the loop with `--allowedTools`,
not only by these prompts.
