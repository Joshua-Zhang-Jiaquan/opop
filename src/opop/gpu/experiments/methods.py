from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from .domain import Method


class ComponentRunner(Protocol):
    def call(self, component: str) -> None: ...


@dataclass(slots=True)
class StrategySpy:
    calls: list[str] = field(default_factory=list)

    def call(self, component: str) -> None:
        self.calls.append(component)


@dataclass(frozen=True, slots=True)
class Strategy:
    components: tuple[str, ...]

    def run(self, runner: ComponentRunner) -> None:
        for component in self.components:
            runner.call(component)


_STRATEGIES: dict[Method, Strategy] = {
    Method.FULL_AUTORESEARCH: Strategy(("analytical_partition", "resource_portfolio", "hierarchical_evolution", "bayesian_optimization", "multi_fidelity", "task21_outer")),
    Method.FULL_NO_AUTORESEARCH: Strategy(("analytical_partition", "resource_portfolio", "fixed_initial_policy", "hierarchical_evolution", "bayesian_optimization", "multi_fidelity")),
    Method.ANALYTICAL_ONLY: Strategy(("analytical_portfolio", "deterministic_first_valid_registered_schedule")),
    Method.NUMERICAL_ONLY: Strategy(("fixed_unfused_regions", "hierarchical_evolution", "bayesian_optimization")),
    Method.FLAT_EVOLUTION: Strategy(("flat_schedule_ir_mutations",)),
    Method.RANDOM_SEARCH: Strategy(("uniform_seeded_statically_valid_registered_candidates",)),
    Method.TRITON_AUTOTUNE: Strategy(("fixed_triton_templates", "native_triton_autotuner")),
}


def strategy_for(method: Method) -> Strategy:
    return _STRATEGIES[method]
