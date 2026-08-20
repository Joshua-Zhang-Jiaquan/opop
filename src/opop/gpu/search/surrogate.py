from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import StrEnum, unique
from hashlib import blake2b
from typing import TYPE_CHECKING, Final, assert_never

from .domain import CandidateParameters, GpuSearchError

if TYPE_CHECKING:
    from .analytical import AnalyticalAdapter

_LENGTHSCALE: Final[float] = 1.0
_LOG2_CAP: Final[float] = 1023.0
_RIDGE: Final[float] = 0.1


@unique
class AcquisitionKind(StrEnum):
    ANALYTICAL = "analytical"
    EI = "ei"
    GAUSSIAN_EI = "gaussian_ei"
    UCB = "ucb"
    RANDOM = "random"


Acquisition = AcquisitionKind


def gaussian_expected_improvement(mean: float, uncertainty: float, best: float, improvement: float) -> float:
    if not math.isfinite(uncertainty) or uncertainty < 0.0:
        raise ValueError("uncertainty must be finite and non-negative")
    delta = mean - best - improvement
    if not math.isfinite(delta):
        raise ValueError("adjusted improvement must be finite")
    if uncertainty == 0.0:
        return max(delta, 0.0)
    z = delta / uncertainty
    cumulative = 0.5 * math.erfc(-z / math.sqrt(2.0))
    density = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    value = delta * cumulative + uncertainty * density
    if not math.isfinite(value):
        raise ValueError("expected improvement must be finite")
    return max(value, 0.0)


@unique
class AblationMode(StrEnum):
    HYBRID = "hybrid"
    NUMERICAL_ONLY = "numerical_only"
    ANALYTICAL_ONLY = "analytical_only"


@unique
class AcquisitionPhase(StrEnum):
    ANALYTICAL = "analytical"
    RANDOM = "random"
    BOOTSTRAP = "bootstrap"
    MODEL = "model"


@dataclass(frozen=True, slots=True)
class AcquisitionParameters:
    kind: AcquisitionKind
    exploration: float = 2.0
    improvement: float = 0.0
    seed: int = 17
    mode: AblationMode = AblationMode.HYBRID

    def __post_init__(self) -> None:
        if not math.isfinite(self.exploration) or self.exploration < 0:
            raise GpuSearchError("exploration must be finite and nonnegative")
        if not math.isfinite(self.improvement):
            raise GpuSearchError("improvement must be finite")
        match self.mode:
            case AblationMode.ANALYTICAL_ONLY:
                if self.kind is not AcquisitionKind.ANALYTICAL:
                    raise GpuSearchError("analytical-only mode requires analytical acquisition")
            case AblationMode.HYBRID | AblationMode.NUMERICAL_ONLY:
                if self.kind is AcquisitionKind.ANALYTICAL:
                    raise GpuSearchError("analytical acquisition requires analytical-only mode")
            case unreachable:
                assert_never(unreachable)


@dataclass(frozen=True, slots=True)
class Observation:
    candidate: CandidateParameters
    value: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            raise GpuSearchError("observation must be finite")


@dataclass(frozen=True, slots=True)
class ObservationRecord:
    candidate: CandidateParameters
    value: float
    successful: bool = True
    full: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            raise GpuSearchError("observation result must be finite")
        if not self.successful or not self.full:
            raise GpuSearchError("observations require successful full results")


@dataclass(frozen=True, slots=True)
class AcquisitionState:
    draw_index: int = 0
    observations: tuple[ObservationRecord, ...] = ()
    oom_limit: int | None = None

    def __post_init__(self) -> None:
        if self.draw_index < 0:
            raise GpuSearchError("draw index must be nonnegative")
        if self.oom_limit is not None and (isinstance(self.oom_limit, bool) or self.oom_limit <= 0):
            raise GpuSearchError("oom limit must be a positive integer")

    def observe(self, result: ObservationRecord) -> AcquisitionState:
        return AcquisitionState(self.draw_index, (*self.observations, result), self.oom_limit)

    def observe_oom(self, vram_bytes: int) -> AcquisitionState:
        """Record that a candidate at this VRAM level OOM'd at evaluation.

        The limit is the minimum of all observed OOM VRAM levels: any candidate
        at or above this threshold will also OOM, so the acquisition strategy
        filters them out before selection.
        """
        if vram_bytes <= 0:
            raise GpuSearchError("oom vram must be positive")
        new_limit = vram_bytes if self.oom_limit is None else min(self.oom_limit, vram_bytes)
        return AcquisitionState(self.draw_index, self.observations, new_limit)

    def advance(self) -> AcquisitionState:
        return AcquisitionState(self.draw_index + 1, self.observations, self.oom_limit)

    def oom_feasible(self, candidate: CandidateParameters) -> bool:
        return self.oom_limit is None or candidate.required_vram_bytes < self.oom_limit


def _solve_linear(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    n = len(rhs)
    augmented = [matrix[i] + [rhs[i]] for i in range(n)]
    for column in range(n):
        pivot = max(range(column, n), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise GpuSearchError("ridge regression is numerically singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        for row in range(column + 1, n):
            factor = augmented[row][column] / pivot_value
            for j in range(column, n + 1):
                augmented[row][j] -= factor * augmented[column][j]
    solution = [0.0] * n
    for row in range(n - 1, -1, -1):
        solution[row] = (augmented[row][n] - sum(augmented[row][j] * solution[j] for j in range(row + 1, n))) / augmented[row][row]
    return solution


@dataclass(frozen=True, slots=True)
class _ModelCache:
    """Observation-derived values computed once per fit(), reused across candidate estimates."""

    features: tuple[tuple[float, float, float], ...]
    spans: tuple[float, float, float]
    feature_means: tuple[float, float, float]
    weights: tuple[float, float, float]
    intercept: float
    positive: bool


@dataclass(slots=True)
class ObservationModel:
    observations: tuple[Observation, ...] = field(default_factory=tuple)
    # init=False keeps _cache out of replace(), preventing stale-cache copy.
    _cache: _ModelCache | None = field(default=None, init=False, repr=False, compare=False)

    def __setattr__(self, name: str, value: object) -> None:
        object.__setattr__(self, name, value)
        if name == "observations":
            # Catches direct assignment that bypasses fit()/tell().
            object.__setattr__(self, "_cache", None)

    def fit(self, observations: tuple[Observation, ...]) -> None:
        values = tuple(observation.value for observation in observations)
        identifiers = tuple(observation.candidate.id for observation in observations)
        if len(observations) < 2 or len(set(identifiers)) != len(identifiers) or len(set(values)) == 1:
            raise GpuSearchError("observations must be non-degenerate")
        self.observations = observations

    def update(self, observation: Observation) -> None:
        self.fit((*self.observations, observation))

    def tell(self, candidate: CandidateParameters, value: float) -> Observation:
        observation = Observation(candidate, value)
        self.observations = (*self.observations, observation)
        return observation

    def estimate(self, candidate: CandidateParameters) -> tuple[float, float]:
        if not self.observations:
            raise GpuSearchError("observation model is not fitted")
        exact = tuple(item.value for item in self.observations if item.candidate.id == candidate.id)
        if exact:
            return exact[-1], 0.0
        distance = self._normalized_distance(candidate)
        if not math.isfinite(distance) or distance < 0.0:
            raise GpuSearchError("model estimate distance must be finite and nonnegative")
        spread = max(item.value for item in self.observations) - min(item.value for item in self.observations)
        if not math.isfinite(spread) or spread < 0.0:
            raise GpuSearchError("model estimate spread must be finite and nonnegative")
        mean = self._trend_mean(candidate)
        if not math.isfinite(mean):
            raise GpuSearchError("model estimate mean must be finite")
        uncertainty = spread * distance / (distance + _LENGTHSCALE)
        if not math.isfinite(uncertainty) or uncertainty < 0.0:
            raise GpuSearchError("model estimate uncertainty must be finite and nonnegative")
        return mean, uncertainty

    @staticmethod
    def _features(candidate: CandidateParameters) -> tuple[float, float, float]:
        tile_m = max(candidate.tile_m, 1)
        tile_n = max(candidate.tile_n, 1)
        stages = max(candidate.stages, 1)
        # The production score is tile_m * tile_n + stages, so the additive
        # contribution of stages is log2(1 + stages / (tile_m * tile_n)). The
        # integer product keeps astronomically large candidates (10**400) exact,
        # and the log-difference is clamped so the fitted mean cannot overflow.
        product = tile_m * tile_n
        stage_feature = min(math.log2(product + stages) - math.log2(product), _LOG2_CAP)
        return (
            math.log2(tile_m),
            math.log2(tile_n),
            stage_feature,
        )

    def _ensure_cache(self) -> _ModelCache:
        if self._cache is not None:
            return self._cache
        rows = tuple((self._features(item.candidate), item.value) for item in self.observations)
        count = len(rows)
        feature_means = tuple(sum(features[i] for features, _ in rows) / count for i in range(3))
        centered = tuple(tuple(features[i] - feature_means[i] for i in range(3)) for features, _ in rows)
        positive = all(value > 0.0 for _, value in rows)
        targets = tuple(math.log2(value) if positive else value for _, value in rows)
        gram = [[0.0] * 3 for _ in range(3)]
        rhs = [0.0] * 3
        for features, value in zip(centered, targets):
            for i in range(3):
                rhs[i] += features[i] * value
                for j in range(3):
                    gram[i][j] += features[i] * features[j]
        for i in range(3):
            gram[i][i] += _RIDGE
        weights = tuple(_solve_linear(gram, rhs))
        intercept = sum(targets) / count
        spans = tuple(
            max(max(features[i] for features, _ in rows) - min(features[i] for features, _ in rows), 1.0)
            for i in range(3)
        )
        features_tuple = tuple(features for features, _ in rows)
        self._cache = _ModelCache(features_tuple, spans, feature_means, weights, intercept, positive)
        return self._cache

    def _normalized_distance(self, candidate: CandidateParameters) -> float:
        cache = self._ensure_cache()
        features = self._features(candidate)
        return min(
            sum(abs(features[i] - obs_features[i]) / cache.spans[i] for i in range(3))
            for obs_features in cache.features
        )

    def _trend_mean(self, candidate: CandidateParameters) -> float:
        cache = self._ensure_cache()
        candidate_features = self._features(candidate)
        target = tuple(candidate_features[i] - cache.feature_means[i] for i in range(3))
        fitted = cache.intercept + sum(cache.weights[i] * target[i] for i in range(3))
        if cache.positive:
            return math.exp2(min(fitted, _LOG2_CAP))
        return fitted

@dataclass(frozen=True, slots=True)
class AcquisitionDecision:
    candidate: CandidateParameters
    value: float
    state: AcquisitionState = AcquisitionState()
    seed: int = 0
    kind: AcquisitionKind = AcquisitionKind.RANDOM
    mode: AblationMode = AblationMode.HYBRID
    phase: AcquisitionPhase = AcquisitionPhase.RANDOM
    pool: tuple[CandidateParameters, ...] = ()
    schedule_id: str = ""


@dataclass(frozen=True, slots=True)
class AcquisitionStrategy:
    parameters: AcquisitionParameters

    def choose(self, candidates: tuple[CandidateParameters, ...], model: ObservationModel | None, analytical: AnalyticalAdapter | None = None) -> AcquisitionDecision:
        if not candidates:
            raise GpuSearchError("candidate pool must not be empty")
        match self.parameters.mode:
            case AblationMode.ANALYTICAL_ONLY:
                return self.decide(candidates, AcquisitionState(), analytical)
            case AblationMode.HYBRID:
                return self._numerical(self._feasible(candidates, analytical, required=False), model)
            case AblationMode.NUMERICAL_ONLY:
                return self._numerical(candidates, model)
            case unreachable:
                assert_never(unreachable)

    def subseed(self, draw_index: int) -> int:
        if draw_index < 0:
            raise GpuSearchError("draw index must be nonnegative")
        return int.from_bytes(blake2b(f"{self.parameters.seed}:{draw_index}".encode(), digest_size=8).digest(), "big")

    def decide(self, candidates: tuple[CandidateParameters, ...], state: AcquisitionState, analytical: AnalyticalAdapter | None = None) -> AcquisitionDecision:
        if not candidates:
            raise GpuSearchError("candidate pool must not be empty")
        match self.parameters.mode:
            case AblationMode.ANALYTICAL_ONLY:
                pool = self._feasible(candidates, analytical, required=True)
                candidate = max(pool, key=lambda item: (item.required_vram_bytes, item.id))
                return self._decision(candidate, float(candidate.required_vram_bytes), state, AcquisitionPhase.ANALYTICAL, pool)
            case AblationMode.NUMERICAL_ONLY:
                return self._numerical_state(candidates, state)
            case AblationMode.HYBRID:
                return self._numerical_state(self._feasible(candidates, analytical, required=False), state)
            case unreachable:
                assert_never(unreachable)

    def _feasible(self, candidates: tuple[CandidateParameters, ...], analytical: AnalyticalAdapter | None, *, required: bool) -> tuple[CandidateParameters, ...]:
        if analytical is None:
            if required:
                raise GpuSearchError("analytical acquisition requires an adapter")
            return candidates
        pool = tuple(candidate for candidate in candidates if analytical.feasible(candidate))
        if not pool:
            raise GpuSearchError("analytical adapter rejected every candidate")
        return pool

    def _numerical_state(self, candidates: tuple[CandidateParameters, ...], state: AcquisitionState) -> AcquisitionDecision:
        # Given an observed OOM limit, candidates at or above that VRAM level
        # will also OOM at evaluation — exclude them before acquisition.
        candidates = tuple(c for c in candidates if state.oom_feasible(c))
        if not candidates:
            raise GpuSearchError("all remaining candidates exceed observed OOM limit")
        match self.parameters.kind:
            case AcquisitionKind.RANDOM:
                return self._decision(random.Random(self.subseed(state.draw_index)).choice(candidates), 0.0, state, AcquisitionPhase.RANDOM, candidates)
            case AcquisitionKind.EI | AcquisitionKind.GAUSSIAN_EI | AcquisitionKind.UCB:
                if len(state.observations) < 2:
                    return self._decision(min(candidates, key=lambda item: item.id), 0.0, state, AcquisitionPhase.BOOTSTRAP, candidates)
                if len({record.value for record in state.observations}) == 1:
                    return self._decision(min(candidates, key=lambda item: item.id), 0.0, state, AcquisitionPhase.BOOTSTRAP, candidates)
                model = ObservationModel()
                model.fit(tuple(Observation(record.candidate, record.value) for record in state.observations))
                choice = self._numerical(candidates, model)
                return self._decision(choice.candidate, choice.value, state, AcquisitionPhase.MODEL, candidates)
            case AcquisitionKind.ANALYTICAL:
                raise GpuSearchError("analytical acquisition cannot enter numerical mode")
            case unreachable:
                assert_never(unreachable)

    def _decision(self, candidate: CandidateParameters, value: float, state: AcquisitionState, phase: AcquisitionPhase, pool: tuple[CandidateParameters, ...]) -> AcquisitionDecision:
        if not math.isfinite(value):
            raise GpuSearchError("acquisition value must be finite")
        from .identity import canonical_schedule_id

        return AcquisitionDecision(candidate, value, state, self.subseed(state.draw_index), self.parameters.kind, self.parameters.mode, phase, pool, str(canonical_schedule_id(candidate)))

    def _numerical(self, candidates: tuple[CandidateParameters, ...], model: ObservationModel | None) -> AcquisitionDecision:
        match self.parameters.kind:
            case AcquisitionKind.RANDOM:
                return AcquisitionDecision(random.Random(self.parameters.seed).choice(candidates), 0.0)
            case AcquisitionKind.EI:
                return self._score(candidates, model, AcquisitionKind.EI)
            case AcquisitionKind.GAUSSIAN_EI:
                return self._score(candidates, model, AcquisitionKind.GAUSSIAN_EI)
            case AcquisitionKind.UCB:
                return self._score(candidates, model, AcquisitionKind.UCB)
            case AcquisitionKind.ANALYTICAL:
                raise GpuSearchError("analytical acquisition cannot enter numerical mode")
            case unreachable:
                assert_never(unreachable)

    def _score(self, candidates: tuple[CandidateParameters, ...], model: ObservationModel | None, kind: AcquisitionKind) -> AcquisitionDecision:
        if model is None:
            raise GpuSearchError("numerical acquisition requires fitted observations")
        best = max(observation.value for observation in model.observations)
        scores = tuple((candidate, self._value(model, candidate, best, kind)) for candidate in candidates)
        candidate, value = max(scores, key=lambda item: (item[1], item[0].id))
        if not math.isfinite(value):
            raise GpuSearchError("acquisition value must be finite")
        return AcquisitionDecision(candidate, value)

    def _value(self, model: ObservationModel, candidate: CandidateParameters, best: float, kind: AcquisitionKind) -> float:
        mean, uncertainty = model.estimate(candidate)
        if not math.isfinite(mean) or not math.isfinite(uncertainty):
            raise GpuSearchError("model estimate must be finite")
        if uncertainty < 0.0:
            raise GpuSearchError("model uncertainty must be non-negative")
        if mean <= 0.0:
            return -math.inf
        match kind:
            case AcquisitionKind.EI:
                if mean + uncertainty < best:
                    return 0.0
                return max(0.0, mean - best - self.parameters.improvement) + uncertainty
            case AcquisitionKind.GAUSSIAN_EI:
                return gaussian_expected_improvement(mean, uncertainty, best, self.parameters.improvement)
            case AcquisitionKind.UCB:
                if mean + uncertainty < best:
                    return 0.0
                return mean + self.parameters.exploration * uncertainty
            case AcquisitionKind.ANALYTICAL | AcquisitionKind.RANDOM:
                raise GpuSearchError("non-model acquisition cannot be scored")
            case unreachable:
                assert_never(unreachable)
