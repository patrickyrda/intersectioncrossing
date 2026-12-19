"""Agent loop: takes `agent-ready` GitHub issues and turns each one into a pull request.

For each ticket:
    implementer -> verifier (retry up to MAX_ATTEMPTS) -> tutor (rerun once if the
    walkthrough is missing) -> push branch -> open PR

Each role runs as a separate `claude -p` process with a fresh context and its own tools.
The script, not the agents, decides PASS/FAIL (verifier verdict + pytest + ruff + scope),
and only the script pushes or talks to GitHub.

Usage, from the repo root with the virtual environment active:
    python scripts/loop.py               # one ticket
    python scripts/loop.py --max 3       # up to three tickets
    python scripts/loop.py --issue 12    # only issue #12
    python scripts/loop.py --dry-run     # show what would run, change nothing
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "prompts"
LOGS = ROOT / "logs"
BASE = "main"
MAX_ATTEMPTS = 3
TUTOR_ATTEMPTS = 2
HOOKS_DIR = ".githooks"
GH_RETRY_DELAYS = (3, 10)  # seconds to wait before retry 1 and retry 2 when GitHub is down
GH_DOWN = re.compile(r"HTTP 50[234]")  # 502 Bad Gateway, 503 Unavailable, 504 Timeout

# Model per role: None = your default model. Aliases: "sonnet", "opus", "haiku".
MODELS: dict[str, str | None] = {"implementer": "opus", "verifier": "opus", "tutor": "sonnet"}
MAX_TURNS = {"implementer": 60, "verifier": 60, "tutor": 30}

READ_TOOLS = [
    "Read",
    "Grep",
    "Glob",
    "Bash(git status *)",
    "Bash(git diff *)",
    "Bash(git log *)",
]
COMMIT_TOOLS = ["Bash(git add *)", "Bash(git commit *)"]
TEST_TOOLS = [
    "Bash(python -m pytest *)",
    "Bash(pytest *)",
    "Bash(python -m ruff *)",
    "Bash(ruff *)",
]
TUTOR_TOOLS = READ_TOOLS + [
    *COMMIT_TOOLS,
    "Edit(learning/**)",
    "Bash(python -c *)",
    "Bash(python learning/scratch/*)",
]
SKIP_LABELS = {"blocked", "in-progress", "human", "needs-review"}


class LoopError(Exception):
    """Something went wrong that a human must look at."""


# ---------------------------------------------------------------- helpers


def say(msg: str = "") -> None:
    """Print a message to the console right away (no buffering)."""
    print(msg, flush=True)


def run(cmd: list[str], *, stdin: str | None = None, check: bool = True):
    """Run a command in the repo root and return the CompletedProcess."""
    result = subprocess.run(
        cmd,
        cwd=ROOT,
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and result.returncode != 0:
        raise LoopError(
            f"`{' '.join(cmd[:4])}` failed:\n{(result.stderr or result.stdout).strip()}"
        )
    return result


def git(*args: str, check: bool = True) -> str:
    """Run a git command and return its output."""
    return run(["git", *args], check=check).stdout.strip()


def gh(*args: str, stdin: str | None = None) -> str:
    """Run a GitHub CLI command (optionally feeding text on stdin) and return its output.

    If GitHub itself is down (HTTP 502/503/504), wait and try again, up to
    len(GH_RETRY_DELAYS) times. Any other error is raised right away.
    """
    for delay in (*GH_RETRY_DELAYS, None):  # None marks the last try
        try:
            return run(["gh", *args], stdin=stdin).stdout.strip()
        except LoopError as err:
            if delay is None or not GH_DOWN.search(str(err)):
                raise
            say(f"    GitHub is unavailable ({' '.join(args[:2])}), retrying in {delay}s...")
            time.sleep(delay)
    raise AssertionError("unreachable")  # the last try always returns or raises


def current_branch() -> str:
    """Return the name of the branch currently checked out."""
    return git("rev-parse", "--abbrev-ref", "HEAD")


def find_claude() -> str:
    """Return the full path of the `claude` program, or stop if it is not installed."""
    path = shutil.which("claude")
    if not path:
        raise LoopError("`claude` was not found on PATH. Install Claude Code and log in first.")
    return path


# ---------------------------------------------------------------- tickets


@dataclass
class Ticket:
    """One GitHub issue, as the loop sees it: number, title and markdown body."""

    number: int
    title: str
    body: str

    def section(self, heading: str) -> str:
        """Return the text under the '## <heading>' of the body, up to the next heading."""
        pattern = rf"^##\s+{re.escape(heading)}\s*$(.*?)(?=^##\s|\Z)"
        m = re.search(pattern, self.body, re.M | re.S | re.I)
        return m.group(1) if m else ""

    @property
    def files_allowed(self) -> list[str]:
        """The paths listed under '## Files allowed': the only files the implementer may edit.

        A note after a path is ignored: '- tests/conftest.py (new helper)' gives
        'tests/conftest.py'. Several paths on one line work too, with commas or backticks.
        """
        files = []
        for line in self.section("Files allowed").splitlines():
            line = line.strip()
            if not line.startswith(("-", "*")):
                continue
            item = line.lstrip("-* ")
            quoted = re.findall(r"`([^`]+)`", item)
            if quoted:  # `backticked` paths: take exactly those
                candidates = quoted
            else:  # drop a trailing note (" (", " -", " —", " #"), then split on commas
                item = re.split(r"\s+(?:\(|-|—|#)", item, maxsplit=1)[0]
                candidates = item.split(",")
            for raw in candidates:
                path = raw.strip().replace("\\", "/").removeprefix("./")
                if path and "..." not in path:  # skip the template's "src/aim/..." placeholder
                    files.append(path)
        return files

    @property
    def depends_on(self) -> list[int]:
        """The issue numbers listed under '## Depends on' (e.g. '#3' gives [3])."""
        return [int(n) for n in re.findall(r"#(\d+)", self.section("Depends on"))]

    @property
    def slug(self) -> str:
        """The title without its [Tnn] tag, as a short file-safe name, e.g. 'encode-and-decode'."""
        title = re.sub(r"^\[T\d+\]\s*", "", self.title)
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40].strip("-")
        return slug or "ticket"

    @property
    def t_number(self) -> str | None:
        """The ticket's T-number from its title, e.g. 'T02' for '[T02] Encode ...', else None."""
        m = re.match(r"\s*\[(T\d+)\]", self.title)
        return m.group(1) if m else None

    @property
    def branch(self) -> str:
        """The branch name for this ticket, e.g. 'agent/12-encoding-and-decode'."""
        return f"agent/{self.number}-{self.slug}"

    @property
    def walkthrough(self) -> str:
        """Where the tutor writes the walkthrough: 'learning/T02-encode-and-decode.md',
        or 'learning/encode-and-decode.md' when the title has no [Tnn] tag."""
        prefix = f"{self.t_number}-" if self.t_number else ""
        return f"learning/{prefix}{self.slug}.md"


def load_ticket(number: int) -> Ticket:
    """Fetch one issue from GitHub by its number."""
    data = json.loads(gh("issue", "view", str(number), "--json", "number,title,body"))
    return Ticket(data["number"], data["title"], data["body"] or "")


def fetch_open_issues() -> list[dict]:
    """All open issues with their labels, in one GitHub call (a snapshot for this run)."""
    raw = gh(
        "issue",
        "list",
        "--state",
        "open",
        "--json",
        "number,title,body,labels",
        "--limit",
        "500",
    )
    return json.loads(raw)


def ready_tickets(open_issues: list[dict]) -> list[Ticket]:
    """Open issues labeled 'agent-ready' and none of the skip labels, oldest first."""
    tickets = []
    for item in open_issues:
        labels = {label["name"] for label in item.get("labels", [])}
        if "agent-ready" not in labels or labels & SKIP_LABELS:
            continue
        tickets.append(Ticket(item["number"], item["title"], item["body"] or ""))
    return sorted(tickets, key=lambda t: t.number)


def open_dependencies(ticket: Ticket, open_numbers: set[int]) -> list[int]:
    """Dependencies that are still open (not merged yet), whatever their label."""
    return [dep for dep in ticket.depends_on if dep in open_numbers]


def render(prompt_file: str, ticket: Ticket, **extra: str) -> str:
    """Fill a prompt file's {{PLACEHOLDERS}} with this ticket's data."""
    text = (PROMPTS / prompt_file).read_text(encoding="utf-8")
    values = {
        "ISSUE_NUMBER": str(ticket.number),
        "ISSUE_TITLE": ticket.title,
        "ISSUE_BODY": ticket.body.strip(),
        "BASE": BASE,
        "WALKTHROUGH": ticket.walkthrough,
        **extra,
    }
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


# ---------------------------------------------------------------- agents


@dataclass
class AgentRun:
    """The outcome of one agent run: final message, session id, error, log file and stats."""

    role: str
    name: str
    text: str = ""
    session_id: str = ""
    error: str = ""
    log: Path = field(default_factory=Path)
    turns: int = 0
    seconds: float = 0.0
    cost: float = 0.0

    def resume_hint(self) -> str:
        """How to reopen this run in Claude Code, e.g. for the PR description."""
        hint = f"`claude --resume {self.name}`"
        return hint + (f" (session id `{self.session_id}`)" if self.session_id else "")


def describe_tool(block: dict) -> str:
    """Turn a tool call into a short line for the console, e.g. 'Bash: pytest -q'."""
    args = block.get("input", {})
    detail = args.get("command") or args.get("file_path") or args.get("pattern") or ""
    return f"{block.get('name', '?')}: {str(detail).splitlines()[0][:90] if detail else ''}"


def first_lines(text: str, count: int, width: int) -> list[str]:
    """The first `count` non-empty lines of a text, each cut to `width` characters."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    cut = [line if len(line) <= width else line[: width - 3] + "..." for line in lines[:count]]
    if len(lines) > count:
        cut.append("...")
    return cut


def duration(seconds: float) -> str:
    """Format a duration for the console, e.g. 134 -> '2m14s', 9.6 -> '10s'."""
    seconds = round(seconds)
    return f"{seconds // 60}m{seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"


def print_summary(run: AgentRun) -> None:
    """Print one agent's stats, session id and the start of its final message."""
    say(
        f"    done: {duration(run.seconds)}, {run.turns} turns, ${run.cost:.2f},"
        f" session {run.session_id or '?'}"
    )
    if run.error:  # first line only: the full error goes to the feedback and the log
        say(f"    ERROR: {first_lines(run.error, 1, 150)[0]}")
    for i, line in enumerate(first_lines(run.text, 3, 150)):
        say(("    final: " if i == 0 else "           ") + line)


def run_agent(role: str, ticket: Ticket, prompt: str, tools: list[str], attempt: int) -> AgentRun:
    """Run one role as a separate `claude -p` process, streaming its actions to the console."""
    name = f"issue-{ticket.number}-{role}-{attempt}"
    LOGS.mkdir(exist_ok=True)
    result = AgentRun(role=role, name=name, log=LOGS / f"{name}.jsonl")
    cmd = [
        find_claude(),
        "-p",
        "--effort",
        "max",
        "--output-format",
        "stream-json",
        "--verbose",
        "--permission-mode",
        "dontAsk",
        "--max-turns",
        str(MAX_TURNS[role]),
        "--name",
        name,
    ]
    if MODELS.get(role):
        cmd += ["--model", MODELS[role]]
    cmd += ["--allowedTools", *tools]

    say(f"  > {role} (attempt {attempt}) - session '{name}'")
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdin and proc.stdout and proc.stderr
    proc.stdin.write(prompt)
    proc.stdin.close()

    last_text = ""
    calls: dict[str, str] = {}  # tool call id -> short description, to name refused calls
    refused: set[str] = set()
    with result.log.open("w", encoding="utf-8") as log:
        for line in proc.stdout:
            log.write(line)
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("type")
            if kind == "system":
                result.session_id = event.get("session_id") or result.session_id
                if event.get("subtype") == "permission_denied":
                    call_id = event.get("tool_use_id", "")
                    refused.add(call_id)
                    say(f"      ! refused: {calls.get(call_id, event.get('tool_name', '?'))}")
            elif kind == "assistant":
                for block in event.get("message", {}).get("content", []):
                    if block.get("type") == "tool_use":
                        calls[block.get("id", "")] = describe_tool(block)
                        say(f"      {describe_tool(block)}")
                    elif block.get("type") == "text" and block.get("text", "").strip():
                        last_text = block["text"]
                        say(f"      » {first_lines(last_text, 1, 110)[0]}")
            elif kind == "result":
                result.session_id = event.get("session_id") or result.session_id
                result.text = event.get("result") or last_text
                result.turns = event.get("num_turns") or 0
                result.seconds = (event.get("duration_ms") or 0) / 1000
                result.cost = event.get("total_cost_usd") or 0.0
                if event.get("is_error") or event.get("subtype") != "success":
                    result.error = f"run ended with '{event.get('subtype')}'"
                # Refusals not reported live (older Claude Code versions) are listed here.
                for denial in event.get("permission_denials") or []:
                    if denial.get("tool_use_id") not in refused:
                        block = {
                            "name": denial.get("tool_name"),
                            "input": denial.get("tool_input") or {},
                        }
                        say(f"      ! refused: {describe_tool(block)}")
    stderr = proc.stderr.read()
    proc.wait()
    if not result.text:
        result.text = last_text
    if proc.returncode != 0 and not result.error:
        result.error = f"agent exited with code {proc.returncode}: {stderr.strip()[:500]}"
    print_summary(result)
    return result


def parse_label(text: str, key: str) -> tuple[str, str]:
    """Read 'KEY: LABEL - reason' from an agent's final message."""
    m = re.search(rf"^\s*{key}:\s*([A-Z]+)\b\s*(?:-\s*(.*))?$", text, re.M)
    if not m:
        return "MISSING", f"no '{key}:' line in the final message"
    return m.group(1), (m.group(2) or "").strip()


# ---------------------------------------------------------------- checks


def commit_leftovers(ticket: Ticket, role: str) -> None:
    """Commit any changes an agent left uncommitted, so nothing is lost."""
    if git("status", "--porcelain"):
        git("add", "-A")
        git("commit", "-m", f"#{ticket.number}: changes left uncommitted by the {role}")


def scope_violations(ticket: Ticket) -> list[str]:
    """Files changed on this branch that the ticket does not allow."""
    allowed = set(ticket.files_allowed)
    changed = git("diff", "--name-only", f"{BASE}...HEAD").splitlines()
    return [
        f
        for f in changed
        if f not in allowed and not f.startswith(("tests/adversarial/", "learning/"))
    ]


def has_walkthrough(ticket: Ticket) -> bool:
    """True if this branch has committed the ticket's walkthrough."""
    changed = git("diff", "--name-only", f"{BASE}...HEAD").splitlines()
    return ticket.walkthrough in changed


def revert_out_of_scope(ticket: Ticket, files: list[str]) -> None:
    """Undo changes to files outside 'Files allowed' (agents cannot undo them themselves)."""
    for path in files:
        on_base = run(["git", "cat-file", "-e", f"{BASE}:{path}"], check=False).returncode == 0
        if on_base:
            git("checkout", BASE, "--", path)
        else:
            git("rm", "-q", "--", path)
    git("commit", "-m", f"#{ticket.number}: loop reverted changes outside 'Files allowed'")


def gates(ticket: Ticket) -> tuple[bool, str]:
    """Checks run by the script itself: pytest, ruff, scope."""
    problems = []
    tests = run([sys.executable, "-m", "pytest", "-q"], check=False)
    if tests.returncode != 0:
        problems.append("pytest failed:\n" + (tests.stdout + tests.stderr)[-3000:])
    lint = run([sys.executable, "-m", "ruff", "check", "."], check=False)
    if lint.returncode != 0:
        problems.append("ruff check failed:\n" + (lint.stdout + lint.stderr)[-2000:])
    extra = scope_violations(ticket)
    if extra:
        problems.append("Files changed outside 'Files allowed': " + ", ".join(extra))
    return (not problems), "\n\n".join(problems)


# ---------------------------------------------------------------- GitHub side


def push(ticket: Ticket) -> None:
    """Push the ticket's branch, refusing anything that is not an agent/ branch."""
    branch = current_branch()
    if branch != ticket.branch or not branch.startswith("agent/"):
        raise LoopError(f"Refusing to push: on branch '{branch}', expected '{ticket.branch}'.")
    git("push", "-u", "origin", branch)


def clear_old_branch(ticket: Ticket) -> None:
    """Delete the ticket's branch left by an earlier run (e.g. a blocked one) to start fresh.

    Refuses if that branch still has an open pull request: deleting it would close the PR.
    """
    branch = ticket.branch
    if not branch.startswith("agent/"):
        raise LoopError(f"Refusing to delete '{branch}': not an agent/ branch.")
    ref = f"refs/heads/{branch}"
    local = run(["git", "rev-parse", "--verify", "--quiet", ref], check=False).returncode == 0
    remote = bool(git("ls-remote", "--heads", "origin", branch))
    if not (local or remote):
        return
    if remote:
        prs = json.loads(gh("pr", "list", "--head", branch, "--state", "open", "--json", "number"))
        if prs:
            raise LoopError(
                f"Branch '{branch}' still has an open pull request (#{prs[0]['number']}). "
                "Merge or close it before running this ticket again."
            )
        git("push", "origin", "--delete", branch)
    if local:
        git("branch", "-D", branch)
    say(f"  - deleted the branch '{branch}' left by an earlier run")


def block(ticket: Ticket, reason: str, details: str, runs: list[AgentRun]) -> None:
    """Stop work on a ticket: push its branch, explain why on the issue, label it 'blocked'."""
    say(f"  ! BLOCKED: {reason}")
    pushed = False
    try:
        if current_branch() == ticket.branch:
            commit_leftovers(ticket, "loop")
            push(ticket)
            pushed = True
    except LoopError as err:
        details += f"\n\n(Could not push the branch: {err})"
    sessions = "\n".join(f"- {r.role}: {r.resume_hint()}" for r in runs) or "- none"
    body = (
        f"**Agent loop: blocked** - {reason}\n\n"
        f"Branch: `{ticket.branch}`" + (" (pushed)" if pushed else " (local only)") + "\n\n"
        f"Agent sessions:\n{sessions}\n\n"
        f"<details><summary>Details</summary>\n\n```\n{details[-6000:]}\n```\n</details>\n"
    )
    try:
        gh("issue", "comment", str(ticket.number), "--body-file", "-", stdin=body)
        gh(
            "issue",
            "edit",
            str(ticket.number),
            "--remove-label",
            "in-progress",
            "--add-label",
            "blocked",
        )
    finally:
        git("switch", BASE, check=False)


def open_pr(
    ticket: Ticket, impl: AgentRun, verdict: AgentRun, tutor: AgentRun, runs: list[AgentRun]
) -> str:
    """Open the pull request for a finished ticket and label the issue 'needs-review'."""
    _, summary = parse_label(impl.text, "STATUS")
    _, reason = parse_label(verdict.text, "VERDICT")
    sessions = "\n".join(f"- {r.role}: {r.resume_hint()}" for r in runs)
    if has_walkthrough(ticket):
        learning = f"- Walkthrough: {ticket.walkthrough}"
    else:
        learning = (
            "- ⚠ **Walkthrough missing**: the tutor could not write it. Its last message:\n\n"
            f"```\n{tutor.text.strip()[-3000:]}\n```"
        )
    body = (
        f"Closes #{ticket.number}\n\n"
        f"## What changed\n{summary}\n\n"
        f"## Verification\n"
        f"- [x] `pytest` passes\n- [x] `ruff check` passes\n- [x] Only allowed files changed\n"
        f"- [x] Verifier verdict: PASS - {reason}\n\n"
        f"<details><summary>Full verifier report</summary>\n\n```\n{verdict.text.strip()}\n```\n"
        f"</details>\n\n"
        f"## Learning material\n{learning}\n\n"
        f"## Agent sessions\n{sessions}\n\n"
        f"## Human review\n- [ ] Walkthrough read\n- [ ] Diff read and understood\n"
    )
    url = gh(
        "pr",
        "create",
        "--base",
        BASE,
        "--head",
        ticket.branch,
        "--title",
        ticket.title,
        "--body-file",
        "-",
        "--label",
        "needs-review",
        stdin=body,
    )
    gh(
        "issue",
        "edit",
        str(ticket.number),
        "--remove-label",
        "in-progress",
        "--add-label",
        "needs-review",
    )
    return url


# ---------------------------------------------------------------- one ticket


def process(ticket: Ticket) -> None:
    """Run one ticket end to end: implement, verify (with retries), tutor, push, PR."""
    say(f"\n=== #{ticket.number} {ticket.title}")
    allowed = ticket.files_allowed
    if not allowed:
        raise LoopError("The ticket has no 'Files allowed' list.")
    clear_old_branch(ticket)

    gh(
        "issue",
        "edit",
        str(ticket.number),
        "--remove-label",
        "agent-ready",
        "--add-label",
        "in-progress",
    )
    git("switch", "-c", ticket.branch)

    runs: list[AgentRun] = []
    feedback = "none"
    impl = verdict = None
    implement_tools = READ_TOOLS + COMMIT_TOOLS + TEST_TOOLS + [f"Edit({path})" for path in allowed]
    verify_tools = READ_TOOLS + COMMIT_TOOLS + TEST_TOOLS + ["Edit(tests/adversarial/**)"]

    for attempt in range(1, MAX_ATTEMPTS + 1):
        impl = run_agent(
            "implementer",
            ticket,
            render("implement.md", ticket, FEEDBACK=feedback),
            implement_tools,
            attempt,
        )
        runs.append(impl)
        status, status_why = parse_label(impl.text, "STATUS")
        if status == "MISSING":  # otherwise the "final:" line above already shows it
            say(f"    ! {status_why}")
        if status == "BLOCKED":
            block(ticket, f"implementer is blocked: {status_why}", impl.text, runs)
            return
        commit_leftovers(ticket, "implementer")

        verdict = run_agent("verifier", ticket, render("verify.md", ticket), verify_tools, attempt)
        runs.append(verdict)
        commit_leftovers(ticket, "verifier")
        label, verdict_why = parse_label(verdict.text, "VERDICT")
        if label == "MISSING":
            say(f"    ! {verdict_why}")
        if label == "BLOCKED":
            block(ticket, f"verifier needs a human decision: {verdict_why}", verdict.text, runs)
            return

        ok, problems = gates(ticket)
        say(
            "    gates: "
            + ("pytest, ruff and scope OK" if ok else f"FAILED - {problems.splitlines()[0]}")
        )
        if label == "PASS" and ok and not impl.error and status == "DONE":
            break
        reverted = scope_violations(ticket)
        if reverted:
            revert_out_of_scope(ticket, reverted)
        feedback = "\n\n".join(
            part
            for part in [
                impl.error and f"Your previous run had a problem: {impl.error}",
                status != "DONE" and f"Your previous final message was invalid ({status_why}).",
                verdict.text.strip(),
                problems,
                reverted
                and "The loop reverted your changes to these files, which are not allowed: "
                + ", ".join(reverted),
            ]
            if part
        )
    else:
        block(ticket, f"still failing after {MAX_ATTEMPTS} attempts", feedback, runs)
        return

    (ROOT / "learning" / "scratch").mkdir(parents=True, exist_ok=True)
    tutor_feedback = "none"
    for attempt in range(1, TUTOR_ATTEMPTS + 1):
        prompt = render("tutor.md", ticket, FEEDBACK=tutor_feedback)
        tutor = run_agent("tutor", ticket, prompt, TUTOR_TOOLS, attempt)
        runs.append(tutor)
        commit_leftovers(ticket, "tutor")
        if has_walkthrough(ticket):
            break
        say(f"    walkthrough missing: {ticket.walkthrough} was not committed")
        tutor_feedback = "\n\n".join(
            part
            for part in [
                tutor.error and f"Your previous run had a problem: {tutor.error}",
                tutor.text.strip() or "(no final message)",
            ]
            if part
        )
    extra = scope_violations(ticket)
    if extra:
        block(
            ticket, "files changed outside 'Files allowed' after the tutor", ", ".join(extra), runs
        )
        return

    push(ticket)
    url = open_pr(ticket, impl, verdict, tutor, runs)
    if not has_walkthrough(ticket):
        say("  ! the PR says the walkthrough is missing")
    git("switch", BASE)
    say(f"  + PR ready for review: {url}")


# ---------------------------------------------------------------- main


def enable_hooks() -> None:
    """Make git use the project's hooks (they strip AI attribution lines from commits)."""
    if not (ROOT / HOOKS_DIR).is_dir():
        return
    if git("config", "--get", "core.hooksPath", check=False) != HOOKS_DIR:
        git("config", "core.hooksPath", HOOKS_DIR)
        say(f"Turned on the project's git hooks (core.hooksPath = {HOOKS_DIR}).")


def preflight() -> None:
    """Check the tools exist, that we are on a clean main, then pull the latest main."""
    for tool in ("git", "gh"):
        if not shutil.which(tool):
            raise LoopError(f"`{tool}` was not found on PATH.")
    find_claude()
    enable_hooks()
    if current_branch() != BASE:
        raise LoopError(f"Switch to '{BASE}' first (you are on '{current_branch()}').")
    if git("status", "--porcelain"):
        raise LoopError("The working tree has uncommitted changes. Commit or stash them first.")
    git("pull", "--ff-only")


def main() -> int:
    """Parse the command-line options and run the loop (or the dry run)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Run the agent loop on agent-ready issues.")
    parser.add_argument("--max", type=int, default=1, help="maximum number of tickets (default 1)")
    parser.add_argument("--issue", type=int, help="only process this issue")
    parser.add_argument(
        "--dry-run", action="store_true", help="show what would run, change nothing"
    )
    args = parser.parse_args()

    try:
        if args.dry_run:
            open_issues = fetch_open_issues()
            open_numbers = {item["number"] for item in open_issues}
            tickets = [load_ticket(args.issue)] if args.issue else ready_tickets(open_issues)
            if not tickets:
                say("No agent-ready tickets.")
            for t in tickets[: args.max]:
                deps = open_dependencies(t, open_numbers)
                say(f"#{t.number} {t.title}")
                say(f"  branch:        {t.branch}")
                say(f"  walkthrough:   {t.walkthrough}")
                say(f"  files allowed: {', '.join(t.files_allowed) or 'NONE (would be refused)'}")
                say(
                    f"  depends on:    {t.depends_on or 'none'}"
                    + (f" (still open: {deps} -> would be skipped)" if deps else "")
                )
                prompt = render("implement.md", t, FEEDBACK="none")
                left = sorted(set(re.findall(r"\{\{[A-Z_]+\}\}", prompt)))
                say(
                    f"  prompt:        {len(prompt)} characters"
                    + (f", unfilled placeholders: {left}" if left else ", all placeholders filled")
                )
            return 0

        preflight()
        open_issues = fetch_open_issues()
        open_numbers = {item["number"] for item in open_issues}
        tickets = [load_ticket(args.issue)] if args.issue else ready_tickets(open_issues)
        done = 0
        for ticket in tickets:
            if done >= args.max:
                break
            deps = open_dependencies(ticket, open_numbers)
            if deps:
                say(f"Skipping #{ticket.number}: depends on open issue(s) {deps}.")
                continue
            try:
                process(ticket)
            except LoopError as err:
                # First two lines: the failing command, then what it answered (e.g. HTTP 503).
                reason = " ".join(first_lines(str(err), 2, 150)[:2]) or "unknown"
                block(ticket, f"loop error - {reason}", str(err), [])
            done += 1
        if done == 0:
            say("Nothing to do: no agent-ready ticket with all dependencies closed.")
        return 0
    except LoopError as err:
        say(f"\nERROR: {err}")
        return 1
    except KeyboardInterrupt:
        say(
            "\nInterrupted. The current ticket may still be labeled 'in-progress' and you may"
            f" be on its branch. To reset: `git switch {BASE}`, then move the label back to"
            " 'agent-ready'."
        )
        return 130


if __name__ == "__main__":
    sys.exit(main())
