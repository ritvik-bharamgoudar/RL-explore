"""Held-out evaluation scenarios: one scenario = one map size, one layout type, one map seed.

The models in models/selected were trained on 100x100 "mixed" maps and their checkpoints
were selected on 100x100 "mixed" maps with seeds 10000-10019. The test scenarios therefore:
    - include 100x100 "mixed" as the in-distribution reference,
    - add larger maps and the "doors" and "corridors" layouts, which training never saw,
    - use map seeds from TEST_SEED_START upwards, far away from every seed used so far.

Seed rule, per condition (size, layout):
    seed = TEST_SEED_START + size_index * 10_000 + layout_index * 1_000 + k,  k = 0, 1, 2, ...
Appending a new size or layout to the end of the lists never changes existing seeds.

    from evaluation.scenarios import make_test_scenarios
    from evaluation.rollout import rollout

    for scenario in make_test_scenarios():
        episode = rollout(policy, scenario.make_env(), scenario.seed, scenario.reset_options())
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from indoor_env.map_generator import CONNECTION_MODES

from .rollout import make_env

# Seeds that have already been used and must never appear in the test set.
TRAINING_SEEDS = (42, 123, 456, 789, 2026)
VALIDATION_SEEDS = tuple(range(10_000, 10_020))

TEST_SEED_START = 1_000_000

TEST_MAP_SIZES = ((100, 100), (150, 150), (200, 200))  # training size first
TEST_LAYOUTS = ("mixed", "doors", "corridors")  # training layout first
TEST_SEEDS_PER_CONDITION = 20


@dataclass(frozen=True)
class Scenario:
    map_size: tuple[int, int]  # (rows, cols)
    layout: str  # "mixed", "doors" or "corridors"
    seed: int

    def reset_options(self) -> dict:
        """Options for env.reset(seed=self.seed, options=...)."""
        return {"connection": self.layout}

    def make_env(self):
        """An environment for this scenario's map size."""
        return make_env(size=self.map_size, room_connection=self.layout)

    @property
    def condition(self) -> str:
        return f"{self.map_size[0]}x{self.map_size[1]} {self.layout}"


def make_test_scenarios(
    map_sizes: tuple[tuple[int, int], ...] = TEST_MAP_SIZES,
    layouts: tuple[str, ...] = TEST_LAYOUTS,
    seeds_per_condition: int = TEST_SEEDS_PER_CONDITION,
) -> list[Scenario]:
    """All held-out test scenarios, ordered by map size, then layout, then seed."""
    if not 1 <= seeds_per_condition <= 1_000 or len(layouts) > 10:
        raise ValueError("the seed rule allows 1-1000 seeds per condition and at most 10 layouts")

    scenarios = [
        Scenario(
            map_size=(int(size[0]), int(size[1])),
            layout=layout,
            seed=TEST_SEED_START + i_size * 10_000 + i_layout * 1_000 + k,
        )
        for i_size, size in enumerate(map_sizes)
        for i_layout, layout in enumerate(layouts)
        for k in range(seeds_per_condition)
    ]
    check_held_out(scenarios)
    return scenarios


def check_held_out(scenarios: list[Scenario]) -> None:
    """Raise if any scenario reuses a training or validation seed, or repeats a seed."""
    seeds = [s.seed for s in scenarios]
    used = set(TRAINING_SEEDS) | set(VALIDATION_SEEDS)
    overlap = sorted(set(seeds) & used)
    if overlap:
        raise ValueError(f"test scenarios reuse training/validation seeds: {overlap[:10]}")
    if len(set(seeds)) != len(seeds):
        raise ValueError("test scenarios contain duplicate seeds")


def check_scenarios_reset(scenarios: list[Scenario]) -> list[Scenario]:
    """Reset the environment on every scenario; return the ones that fail.

    IndoorEnv.reset raises when the start cell has no reachable frontier, so a scenario
    that fails here cannot be evaluated.
    """
    failed = []
    envs = {}
    for scenario in scenarios:
        env = envs.setdefault(scenario.map_size, scenario.make_env())
        try:
            env.reset(seed=scenario.seed, options=scenario.reset_options())
        except (RuntimeError, ValueError):
            failed.append(scenario)
    for env in envs.values():
        env.close()
    return failed


def save_scenarios(scenarios: list[Scenario], path: str | Path) -> None:
    """Write scenarios to a CSV manifest (map_rows, map_cols, layout, seed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["map_rows", "map_cols", "layout", "seed"])
        for s in scenarios:
            writer.writerow([s.map_size[0], s.map_size[1], s.layout, s.seed])


def load_scenarios(path: str | Path) -> list[Scenario]:
    """Read a CSV manifest written by save_scenarios."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        scenarios = [
            Scenario((int(row["map_rows"]), int(row["map_cols"])), row["layout"], int(row["seed"]))
            for row in csv.DictReader(f)
        ]
    check_held_out(scenarios)
    return scenarios
