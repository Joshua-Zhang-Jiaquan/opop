from __future__ import annotations

import dataclasses
import importlib
from types import SimpleNamespace

import pytest

from opop.gpu.search.analytical import (
    AnalyticalBackendUnavailable,
    DeterministicAnalyticalAdapter,
    OrToolsAnalyticalAdapter,
    ScipAnalyticalAdapter,
)
from opop.gpu.search.domain import CandidateParameters, GpuSearchError
from opop.gpu.search.mutation import REGISTERED_REWRITES, RegisteredRewrite, RewriteKind
from opop.gpu.search.surrogate import (
    AblationMode,
    AcquisitionKind,
    AcquisitionParameters,
    AcquisitionStrategy,
    Observation,
    ObservationModel,
)


def _candidates() -> tuple[CandidateParameters, ...]:
    return (
        CandidateParameters("small", 2, 2, 1),
        CandidateParameters("wide", 8, 2, 1),
        CandidateParameters("fast", 8, 8, 2),
    )


def _model() -> ObservationModel:
    candidates = _candidates()
    model = ObservationModel()
    model.fit((Observation(candidates[0], 1.0), Observation(candidates[1], 3.0)))
    return model


def test_adapters_import_optional_backends_only_on_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given module import is observed at the optional dependency seam.
    loaded: list[str] = []

    def fake_import(name: str) -> None:
        loaded.append(name)
        return None

    monkeypatch.setattr(importlib, "import_module", fake_import)

    # When GPU-specific adapters are constructed, then imports stay lazy and typed.
    OrToolsAnalyticalAdapter()
    ScipAnalyticalAdapter()
    assert loaded == ["ortools", "pyscipopt"]


def test_unavailable_analytical_backend_has_typed_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given an absent optional package.
    def unavailable(name: str) -> None:
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(importlib, "import_module", unavailable)

    # When an adapter is constructed, then its backend identity is retained.
    with pytest.raises(AnalyticalBackendUnavailable, match="ortools"):
        OrToolsAnalyticalAdapter()


class _Expression:
    def __init__(self, value: tuple[str, int]) -> None:
        self.value = value

    def __le__(self, value: int) -> tuple[str, tuple[str, int], int]:
        return ("le", self.value, value)


class _Binary:
    def __eq__(self, value: int) -> tuple[str, int]:
        return ("selected", value)

    def __rmul__(self, value: int) -> _Expression:
        return _Expression(("resource", value))


class _OrToolsModel:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def NewBoolVar(self, name: str) -> _Binary:
        self.calls.append(("var", name))
        return _Binary()

    def Add(self, constraint: object) -> None:
        self.calls.append(("add", constraint))

    def Maximize(self, value: _Binary) -> None:
        self.calls.append(("maximize", value))


def test_ortools_adapter_formulates_and_solves_a_resource_bounded_binary_model(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given a faithful lazy CP-SAT module matching every adapter API call.
    created: list[_OrToolsModel] = []

    def model() -> _OrToolsModel:
        result = _OrToolsModel()
        created.append(result)
        return result

    class Solver:
        def Solve(self, value: _OrToolsModel) -> int:
            return 1 if ("add", ("le", ("resource", 4096), 4096)) in value.calls else 2

    module = SimpleNamespace(CpModel=model, CpSolver=Solver, OPTIMAL=1, FEASIBLE=3)
    imported: list[str] = []

    def fake_import(name: str) -> SimpleNamespace:
        imported.append(name)
        return module

    monkeypatch.setattr(importlib, "import_module", fake_import)

    # When the available VRAM changes across the candidate's exact resource boundary.
    feasible = OrToolsAnalyticalAdapter(4096).solve(CandidateParameters("fit", 2, 2, 1))
    infeasible = OrToolsAnalyticalAdapter(1).solve(CandidateParameters("no-fit", 2, 2, 1))

    # Then construction stays lazy and every model, variable, resource, objective, and solve call is bound.
    assert feasible.feasible
    assert not infeasible.feasible
    assert imported == ["ortools", "ortools.sat.python.cp_model", "ortools", "ortools.sat.python.cp_model"]
    assert [item.calls for item in created] == [
        [("var", "selected"), ("add", ("selected", 1)), ("add", ("le", ("resource", 4096), 4096)), ("maximize", created[0].calls[0][1])],
        [("var", "selected"), ("add", ("selected", 1)), ("add", ("le", ("resource", 4096), 1)), ("maximize", created[1].calls[0][1])],
    ]


class _ScipModel:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def addVar(self, name: str, vtype: str) -> _Binary:
        self.calls.append(("var", (name, vtype)))
        return _Binary()

    def addCons(self, constraint: object) -> None:
        self.calls.append(("constraint", constraint))

    def setObjective(self, value: _Binary, direction: str) -> None:
        self.calls.append(("objective", (value, direction)))

    def optimize(self) -> None:
        self.calls.append(("solve", "optimize"))

    def getStatus(self) -> str:
        return "optimal" if ("constraint", ("le", ("resource", 4096), 4096)) in self.calls else "infeasible"


def test_scip_adapter_formulates_and_solves_a_resource_bounded_binary_model(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given a faithful lazy SCIP module matching every adapter API call.
    created: list[_ScipModel] = []

    def model(name: str) -> _ScipModel:
        assert name == "gpu-feasibility"
        result = _ScipModel()
        created.append(result)
        return result

    module = SimpleNamespace(Model=model)
    imported: list[str] = []

    def fake_import(name: str) -> SimpleNamespace:
        imported.append(name)
        return module

    monkeypatch.setattr(importlib, "import_module", fake_import)

    # When available VRAM changes across the candidate's exact resource boundary.
    feasible = ScipAnalyticalAdapter(4096).solve(CandidateParameters("fit", 2, 2, 1))
    infeasible = ScipAnalyticalAdapter(1).solve(CandidateParameters("no-fit", 2, 2, 1))

    # Then construction stays lazy and every model, variable, resource, objective, and solve call is bound.
    assert feasible.feasible
    assert not infeasible.feasible
    assert imported == ["pyscipopt", "pyscipopt", "pyscipopt", "pyscipopt"]
    assert [item.calls for item in created] == [
        [("var", ("selected", "B")), ("constraint", ("selected", 1)), ("constraint", ("le", ("resource", 4096), 4096)), ("objective", (created[0].calls[0][1], "maximize")), ("solve", "optimize")],
        [("var", ("selected", "B")), ("constraint", ("selected", 1)), ("constraint", ("le", ("resource", 4096), 1)), ("objective", (created[1].calls[0][1], "maximize")), ("solve", "optimize")],
    ]


def test_ortools_adapter_optional_real_module_smoke() -> None:
    # Given the optional package is installed in this environment.
    pytest.importorskip("ortools.sat.python.cp_model")

    # When the real adapter solves a bounded candidate.
    result = OrToolsAnalyticalAdapter(4096).solve(CandidateParameters("fit", 2, 2, 1))

    # Then the real module accepts the same model contract.
    assert result.feasible


def test_scip_adapter_optional_real_module_smoke() -> None:
    # Given the optional package is installed in this environment.
    pytest.importorskip("pyscipopt")

    # When the real adapter solves a bounded candidate.
    result = ScipAnalyticalAdapter(4096).solve(CandidateParameters("fit", 2, 2, 1))

    # Then the real module accepts the same model contract.
    assert result.feasible


def test_deterministic_fake_reports_vram_feasibility() -> None:
    # Given a small deterministic VRAM budget.
    adapter = DeterministicAnalyticalAdapter(8 * 1024)

    # When candidates cross the capacity boundary, then feasibility is exact.
    assert adapter.feasible(CandidateParameters("ok", 2, 2, 1))
    assert not adapter.feasible(CandidateParameters("no", 4, 4, 1))


def test_registered_rewrites_are_closed_and_generate_lineage() -> None:
    # Given every registered rewrite ID and a parent candidate.
    parent = _candidates()[0]

    # When each rewrite is applied, then every child has changed identity, content, and lineage.
    children = tuple(RegisteredRewrite(kind, 1).generate(parent) for kind in REGISTERED_REWRITES)
    assert {child.rewrite for child in children} == set(RewriteKind)
    assert all(child.parent_id == parent.id for child in children)
    assert all(child.candidate.id != parent.id for child in children)
    assert all(child.candidate != parent for child in children)


def test_rewrite_rejects_unknown_or_unbounded_parameters() -> None:
    # Given invalid rewrite inputs.
    with pytest.raises(GpuSearchError, match="delta"):
        RegisteredRewrite(RewriteKind.TILE_M, 0)

    # When an unknown registry ID is requested, then the closed registry rejects it.
    with pytest.raises(GpuSearchError, match="unknown rewrite"):
        RegisteredRewrite.from_id("unknown", 1)


def test_ei_ucb_and_random_make_deterministic_choices() -> None:
    # Given fitted observations and a sealed acquisition seed.
    candidates = _candidates()
    model = _model()

    # When each supported acquisition chooses, then choices are reproducible and valid.
    ei = AcquisitionStrategy(AcquisitionParameters(AcquisitionKind.EI, seed=17))
    ucb = AcquisitionStrategy(AcquisitionParameters(AcquisitionKind.UCB, exploration=2.0, seed=17))
    random = AcquisitionStrategy(AcquisitionParameters(AcquisitionKind.RANDOM, seed=17))
    assert ei.choose(candidates, model).candidate.id == "fast"
    assert ucb.choose(candidates, model).candidate.id == "fast"
    assert random.choose(candidates, model) == random.choose(candidates, model)


def test_observation_model_fit_update_and_tell_reject_invalid_data() -> None:
    # Given a fitted finite, non-degenerate model.
    candidates = _candidates()
    model = _model()

    # When new evidence is added, then it is retained as an observation.
    model.update(Observation(candidates[2], 5.0))
    observation = model.tell(candidates[2], 6.0)
    assert observation.value == 6.0
    assert len(model.observations) == 4

    # Then nonfinite and degenerate evidence is rejected at the boundary.
    with pytest.raises(GpuSearchError, match="finite"):
        Observation(candidates[0], float("nan"))
    with pytest.raises(GpuSearchError, match="degenerate"):
        ObservationModel().fit((Observation(candidates[0], 1.0), Observation(candidates[1], 1.0)))


def test_acquisition_rejects_invalid_parameters_and_supports_ablations() -> None:
    # Given a finite candidate pool and deterministic fake analytical feasibility.
    candidates = _candidates()
    adapter = DeterministicAnalyticalAdapter(20 * 1024)

    # When each ablation runs, then numerical ignores feasibility and analytical filters it.
    numerical = AcquisitionStrategy(AcquisitionParameters(AcquisitionKind.EI, seed=17, mode=AblationMode.NUMERICAL_ONLY))
    analytical = AcquisitionStrategy(AcquisitionParameters(AcquisitionKind.ANALYTICAL, seed=17, mode=AblationMode.ANALYTICAL_ONLY))
    assert numerical.choose(candidates, _model(), adapter).candidate.id == "fast"
    assert analytical.choose(candidates, None, adapter).candidate.id == "wide"

    # Then invalid numeric parameters fail closed.
    with pytest.raises(GpuSearchError, match="exploration"):
        AcquisitionParameters(AcquisitionKind.UCB, exploration=float("inf"))


def test_cache_invalidates_on_observation_mutation_bypass() -> None:
    candidates = _candidates()
    probe = candidates[2]

    model = ObservationModel()
    model.fit((Observation(candidates[0], 1.0), Observation(candidates[1], 3.0)))
    model.estimate(probe)

    new_observations = (Observation(candidates[0], 10.0), Observation(candidates[1], 30.0))

    fresh = ObservationModel()
    fresh.fit(new_observations)
    expected = fresh.estimate(probe)

    model.observations = new_observations
    assert model.estimate(probe) == expected

    model.observations = (Observation(candidates[0], 1.0), Observation(candidates[1], 3.0))
    model.estimate(probe)
    replaced = dataclasses.replace(model, observations=new_observations)
    assert replaced.estimate(probe) == expected
