from __future__ import annotations

import importlib
from dataclasses import dataclass
from enum import StrEnum, unique
from typing import Final, Protocol

from .domain import CandidateParameters, GpuSearchError

# H100 SXM has 80GB of HBM; the synthetic feasibility gate must not cap kernels
# below the declared target architecture (the previous 16GB default limited
# tile products to 2**23 elements on an 80GB device).
DEFAULT_AVAILABLE_VRAM_BYTES: Final[int] = 80 * 1024 * 1024 * 1024


class AnalyticalBackendUnavailable(GpuSearchError):
    def __init__(self, backend: str) -> None:
        self.backend = backend
        super().__init__(f"analytical backend unavailable: {backend}")


class AnalyticalAdapter(Protocol):
    """Structural contract for feasibility gates. The VRAM ceiling is part of the
    gate identity: strict replay must apply the same ceiling the run recorded."""

    @property
    def available_vram_bytes(self) -> int: ...

    def feasible(self, candidate: CandidateParameters) -> bool: ...


@unique
class AnalyticalStatus(StrEnum):
    FEASIBLE = "feasible"
    INFEASIBLE = "infeasible"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class AnalyticalResult:
    status: AnalyticalStatus

    @property
    def feasible(self) -> bool:
        return self.status is AnalyticalStatus.FEASIBLE


@dataclass(frozen=True, slots=True)
class DeterministicAnalyticalAdapter:
    available_vram_bytes: int = DEFAULT_AVAILABLE_VRAM_BYTES

    def __post_init__(self) -> None:
        if self.available_vram_bytes < 0:
            raise GpuSearchError("available VRAM must be nonnegative")

    def feasible(self, candidate: CandidateParameters) -> bool:
        return self.solve(candidate).feasible

    def solve(self, candidate: CandidateParameters) -> AnalyticalResult:
        return AnalyticalResult(
            AnalyticalStatus.FEASIBLE if candidate.required_vram_bytes <= self.available_vram_bytes else AnalyticalStatus.INFEASIBLE
        )


class OrToolsAnalyticalAdapter(DeterministicAnalyticalAdapter):
    def __init__(self, available_vram_bytes: int = DEFAULT_AVAILABLE_VRAM_BYTES) -> None:
        try:
            importlib.import_module("ortools")
        except ModuleNotFoundError as error:
            raise AnalyticalBackendUnavailable("ortools") from error
        super().__init__(available_vram_bytes)

    def solve(self, candidate: CandidateParameters) -> AnalyticalResult:
        try:
            cp_model = importlib.import_module("ortools.sat.python.cp_model")
            model = cp_model.CpModel()
            selected = model.NewBoolVar("selected")
            model.Add(selected == 1)
            model.Add(candidate.required_vram_bytes * selected <= self.available_vram_bytes)
            model.Maximize(selected)
            status = cp_model.CpSolver().Solve(model)
            feasible = {cp_model.OPTIMAL, cp_model.FEASIBLE}
            return AnalyticalResult(AnalyticalStatus.FEASIBLE if status in feasible else AnalyticalStatus.INFEASIBLE)
        except (AttributeError, ModuleNotFoundError):
            return AnalyticalResult(AnalyticalStatus.ERROR)


class ScipAnalyticalAdapter(DeterministicAnalyticalAdapter):
    def __init__(self, available_vram_bytes: int = DEFAULT_AVAILABLE_VRAM_BYTES) -> None:
        try:
            importlib.import_module("pyscipopt")
        except ModuleNotFoundError as error:
            raise AnalyticalBackendUnavailable("pyscipopt") from error
        super().__init__(available_vram_bytes)

    def solve(self, candidate: CandidateParameters) -> AnalyticalResult:
        try:
            scip = importlib.import_module("pyscipopt")
            model = scip.Model("gpu-feasibility")
            selected = model.addVar("selected", vtype="B")
            model.addCons(selected == 1)
            model.addCons(candidate.required_vram_bytes * selected <= self.available_vram_bytes)
            model.setObjective(selected, "maximize")
            model.optimize()
            status = str(model.getStatus()).lower()
            return AnalyticalResult(AnalyticalStatus.FEASIBLE if status in {"optimal", "feasible"} else AnalyticalStatus.INFEASIBLE)
        except (AttributeError, ModuleNotFoundError):
            return AnalyticalResult(AnalyticalStatus.ERROR)
