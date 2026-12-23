"""Genetic algorithm skeleton: configuration, result and main loop (specs/ga.md#skeleton)."""

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass

from aim.crossover import order_crossover
from aim.fcfs import fcfs
from aim.fitness import OBJECTIVES, SWITCH_TIME, evaluate
from aim.model import Vehicle
from aim.mutation import MutationWeights, make_mutation

CrossoverFn = Callable[[str, str, random.Random], str]
MutationFn = Callable[[str, random.Random], str]

_IMPROVEMENT_TOL: float = 1e-9


@dataclass(frozen=True)
class GAConfig:
    """Configuration for a genetic algorithm run.

    Every field is validated on construction; an invalid value raises
    ``ValueError`` naming the offending field.
    """

    pop_size: int = 50
    generations: int = 200
    tournament_size: int = 3
    elite: int = 2
    crossover_rate: float = 0.9
    mutation_rate: float = 0.2
    patience: int | None = 50
    time_limit_s: float | None = None
    seed: int = 0
    objective: str = "clearing_time"
    switch_time: float = SWITCH_TIME
    top_k: int = 5
    mutation_weights: MutationWeights = MutationWeights()
    max_group_size: int = 3

    def __post_init__(self) -> None:
        """Validate every field; raise ``ValueError`` naming the faulty field."""
        if self.pop_size < 2:
            raise ValueError(f"pop_size must be >= 2, got {self.pop_size!r}")
        if self.generations < 0:
            raise ValueError(f"generations must be >= 0, got {self.generations!r}")
        if not 1 <= self.tournament_size <= self.pop_size:
            raise ValueError(
                f"tournament_size must be in [1, pop_size], got {self.tournament_size!r}"
            )
        if not 0 <= self.elite < self.pop_size:
            raise ValueError(f"elite must be in [0, pop_size), got {self.elite!r}")
        if not math.isfinite(self.crossover_rate) or not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError(
                f"crossover_rate must be finite and in [0, 1], got {self.crossover_rate!r}"
            )
        if not math.isfinite(self.mutation_rate) or not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError(
                f"mutation_rate must be finite and in [0, 1], got {self.mutation_rate!r}"
            )
        if self.patience is not None and self.patience < 1:
            raise ValueError(f"patience must be None or >= 1, got {self.patience!r}")
        if self.time_limit_s is not None and (
            not math.isfinite(self.time_limit_s) or self.time_limit_s <= 0.0
        ):
            raise ValueError(
                f"time_limit_s must be None or finite and > 0, got {self.time_limit_s!r}"
            )
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}, got {self.objective!r}")
        if not math.isfinite(self.switch_time) or self.switch_time < 0.0:
            raise ValueError(f"switch_time must be finite and >= 0, got {self.switch_time!r}")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k!r}")
        if not isinstance(self.mutation_weights, MutationWeights):
            raise ValueError(
                "mutation_weights must be a MutationWeights instance, "
                f"got {self.mutation_weights!r}"
            )
        if (
            isinstance(self.max_group_size, bool)
            or not isinstance(self.max_group_size, int)
            or self.max_group_size < 2
        ):
            raise ValueError(f"max_group_size must be an int >= 2, got {self.max_group_size!r}")


@dataclass(frozen=True)
class GAResult:
    """Outcome of a genetic algorithm run.

    Attributes:
        best_code: Best lane-label code found (first in ranking order).
        best_fitness: Fitness of ``best_code``.
        top_codes: Up to ``top_k`` best distinct evaluated codes in ranking order.
        history: Best fitness so far after initialization and after each generation.
        generations_run: Number of generations completed.
        runtime_s: Wall-clock duration of the run in seconds.
        seed: Random seed used for the run.
        stop_reason: One of ``"generations"``, ``"patience"``, ``"time_limit"``
            or ``"single_solution"``.
    """

    best_code: str
    best_fitness: float
    top_codes: list[tuple[str, float]]
    history: list[float]
    generations_run: int
    runtime_s: float
    seed: int
    stop_reason: str


def _rank_key(code: str, fitness: float) -> tuple[float, str]:
    """Return the ranking key: fitness rounded to 9 decimals, then code alphabetically."""
    return (round(fitness, 9), code)


def _tournament_select(
    population: list[str],
    cache: dict[str, float],
    tournament_size: int,
    rng: random.Random,
) -> str:
    """Draw ``tournament_size`` codes from ``population`` and return the best by ranking."""
    contenders = rng.sample(population, tournament_size)
    return min(contenders, key=lambda code: _rank_key(code, cache[code]))


def run_ga(
    vehicles: list[Vehicle],
    config: GAConfig | None = None,
    crossover: CrossoverFn = order_crossover,
    mutation: MutationFn | None = None,
) -> GAResult:
    """Run the genetic algorithm to find a low-fitness passing-order code.

    Args:
        vehicles: Vehicles approaching the intersection; not modified.
        config: Algorithm configuration; ``None`` uses ``GAConfig()``.
        crossover: Crossover operator ``(parent1, parent2, rng) -> child``.
        mutation: Mutation operator ``(code, rng) -> mutated_code``; ``None``
            builds ``make_mutation(vehicles, config.mutation_weights,
            max_group_size=config.max_group_size)``.

    Returns:
        A ``GAResult`` containing the best code, top ranked codes, fitness
        history, and run metadata.
    """
    start_time = time.perf_counter()
    cfg = GAConfig() if config is None else config
    rng = random.Random(cfg.seed)
    mutation_fn = (
        make_mutation(vehicles, cfg.mutation_weights, max_group_size=cfg.max_group_size)
        if mutation is None
        else mutation
    )

    fcfs_code = fcfs(vehicles)

    if len({v.lane for v in vehicles}) < 2:
        fitness = evaluate(fcfs_code, vehicles, cfg.objective, cfg.switch_time)
        return GAResult(
            best_code=fcfs_code,
            best_fitness=fitness,
            top_codes=[(fcfs_code, fitness)],
            history=[fitness],
            generations_run=0,
            runtime_s=time.perf_counter() - start_time,
            seed=cfg.seed,
            stop_reason="single_solution",
        )

    cache: dict[str, float] = {}

    def eval_code(code: str) -> float:
        if code not in cache:
            cache[code] = evaluate(code, vehicles, cfg.objective, cfg.switch_time)
        return cache[code]

    # Build initial population: FCFS first, then random valid shuffles.
    population: list[str] = [fcfs_code]
    base_labels = list(fcfs_code)
    while len(population) < cfg.pop_size:
        shuffled = base_labels.copy()
        rng.shuffle(shuffled)
        population.append("".join(shuffled))

    for code in population:
        eval_code(code)

    best_so_far = min(cache.values())
    reference_best = best_so_far
    history: list[float] = [best_so_far]
    generations_run = 0
    stagnation = 0
    stop_reason = ""

    while True:
        if generations_run >= cfg.generations:
            stop_reason = "generations"
            break
        if cfg.patience is not None and stagnation >= cfg.patience:
            stop_reason = "patience"
            break
        if cfg.time_limit_s is not None and (time.perf_counter() - start_time) >= cfg.time_limit_s:
            stop_reason = "time_limit"
            break

        ranked_pop = sorted(population, key=lambda code: _rank_key(code, cache[code]))
        next_population: list[str] = ranked_pop[: cfg.elite]

        while len(next_population) < cfg.pop_size:
            parent1 = _tournament_select(population, cache, cfg.tournament_size, rng)
            parent2 = _tournament_select(population, cache, cfg.tournament_size, rng)
            if rng.random() < cfg.crossover_rate:
                child = crossover(parent1, parent2, rng)
            else:
                child = parent1
            if rng.random() < cfg.mutation_rate:
                child = mutation_fn(child, rng)
            next_population.append(child)

        for code in next_population:
            fitness = eval_code(code)
            if fitness < best_so_far:
                best_so_far = fitness

        population = next_population
        generations_run += 1
        history.append(best_so_far)

        if reference_best - best_so_far > _IMPROVEMENT_TOL:
            reference_best = best_so_far
            stagnation = 0
        else:
            stagnation += 1

    ranked_all = sorted(cache.items(), key=lambda item: _rank_key(item[0], item[1]))
    top_codes = ranked_all[: cfg.top_k]
    best_code, best_fitness = top_codes[0]

    return GAResult(
        best_code=best_code,
        best_fitness=best_fitness,
        top_codes=top_codes,
        history=history,
        generations_run=generations_run,
        runtime_s=time.perf_counter() - start_time,
        seed=cfg.seed,
        stop_reason=stop_reason,
    )
