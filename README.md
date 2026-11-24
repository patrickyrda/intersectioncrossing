# Autonomous Crossing Management (AI50, UTBM, Fall 2026)

A central V2I controller decides the passing order of autonomous vehicles at an
intersection, to minimize the total clearing time with zero collisions.
Methods: FCFS (baseline) and a Genetic Algorithm. Simulation: SUMO via TraCI.

## Setup (Windows, PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e . -r requirements-dev.txt
git config core.hooksPath .githooks   # strips AI attribution lines from commit messages
```

## Check everything works
```powershell
pytest
ruff check .
ruff format --check .
```

## Layout
See `CLAUDE.md` (repository layout and project rules) and `specs/` (what the code must do).
