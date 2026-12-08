# CLAUDE.md - Autonomous Crossing Management (AI50, UTBM, Fall 2026)

This file is read by every agent at the start of every run. Keep it short:
details live in `specs/`.

## The project in one paragraph
A central V2I controller decides the passing order of autonomous vehicles at an
intersection without traffic lights or pedestrians. Goal: minimize the total clearing time (or, as an option, the average waiting time), with zero collisions. Methods: FCFS (baseline), Genetic
Algorithm (main method) and a Seq2Seq model. Simulation: SUMO, controlled from Python through TraCI. Stages: one
intersection with one-way roads, then two-way roads, then two adjacent
intersections.

**Source of truth: `specs/`.** If the code and a spec disagree, the spec wins.
If a spec is unclear or missing, stop and say so in your output. Never guess.

## Repository layout
- `src/aim/` - Python package (model, encoding, fitness, fcfs, ga, sumo_env...)
- `tests/` - pytest tests, named after the module they test (`test_encoding.py`...)
- `tests/adversarial/` - tests written by the verifier only
- `specs/` - what the code must do; read the linked section before coding
- `prompts/` - prompts used by the agent loop
- `scripts/` - helper scripts, including the agent loop
- `results/` - experiment results as CSV (committed)
- `sumo_output/` - raw SUMO output (ignored by git)
- `learning/` - one walkthrough per ticket (`learning/T<nn>-<ticket-title>.md`, e.g. `learning/T02-encode-and-decode-passing-orders.md`), written by the tutor
- `report/` - project report, written by the team; the loop's agents never edit it

## Domain rules (never break these)
- A solution is a sequence of lane labels, e.g. `"LRUDLL"`. The k-th occurrence
  of label X is the k-th car of lane X. Never encode vehicle IDs directly.
- No overtaking: the cars of one lane always cross in their arrival order.
- Crossover and mutation must keep the number of each label.
- FCFS = the labels in arrival order. It is always in the GA's initial
  population.
- Fitness: total clearing time by default; average waiting time as an option.
  Both are computed from each vehicle's arrival time, movement, crossing time,
  and the switching time between conflicting movements, and both are always
  reported as KPIs.
- Optimizers (FCFS, GA) never import SUMO or TraCI: they only work on
  Python `Vehicle` objects. Only `sumo_env` talks to SUMO.
- Every random function takes a seed or a `random.Random`; tests use fixed seeds.
- Do not use recursion; use loops.

## Coding conventions
- Python 3.11+. Standard library first; numpy is allowed. Ask before adding any
  other dependency, and list it in `requirements.txt`.
- Type hints and a short docstring on every public function. Dataclasses for data.
- Small, pure functions; no global state; no `print` in library code (use `logging`).
- Units: seconds and metres.
- The project is developed on Windows: use `pathlib` for paths and keep Python
  code OS-independent.

## Tests
- Run `pytest -q` from the repo root before finishing. Every test must pass.
- Every new function gets tests: a normal case, an edge case, and the domain
  rules above.
- Tests that need SUMO are marked `@pytest.mark.sumo`.
- For small instances (8 cars or fewer), compare optimizers with brute force.
- Before finishing, run `ruff check --fix .` and `ruff format .`; the code must pass `ruff check` with no errors.

## Rules for agents
- Work on one ticket only. Touch only the files listed under "Files allowed".
  If another file must change, stop and explain why.
- Never push to `main`, never merge, never force-push, never rewrite history.
- Never edit `specs/`, never edit the verifier's tests.
- Agents run by the loop never edit `report/`.
- Commit messages: `T01: short description (#<issue number>)`.
- Never add `Co-Authored-By` lines, "Generated with Claude Code" or session links
  to commits or pull requests.
- If the ticket is ambiguous or you are blocked, write the question in your
  output and stop.
