from __future__ import annotations

from dataclasses import dataclass

from .domain import AttemptOutcome, EvaluationFailure, Fidelity, GpuSearchError


LADDER = (Fidelity.STATIC, Fidelity.COMPILE, Fidelity.MICRO, Fidelity.REPRESENTATIVE, Fidelity.FULL_TUNING)


def promoted_fidelities(failure: EvaluationFailure | None) -> tuple[Fidelity, ...]:
    """Return the contiguous evidence ladder reached by a classified attempt."""
    match failure:
        case None:
            return LADDER
        case EvaluationFailure.REJECTED | EvaluationFailure.INFEASIBLE | EvaluationFailure.NONFINITE:
            return (Fidelity.STATIC,)
        case EvaluationFailure.COMPILE:
            return (Fidelity.STATIC, Fidelity.COMPILE)
        case EvaluationFailure.VERIFY | EvaluationFailure.OOM | EvaluationFailure.KERNEL_TIMEOUT:
            return (Fidelity.STATIC, Fidelity.COMPILE, Fidelity.MICRO)
        case EvaluationFailure.MEASUREMENT_TIMEOUT:
            return (Fidelity.STATIC, Fidelity.COMPILE, Fidelity.MICRO, Fidelity.REPRESENTATIVE)


@dataclass(frozen=True, slots=True)
class PromotionState:
    completed: tuple[Fidelity, ...] = ()
    stopped: bool = False

    def accept(self, outcome: AttemptOutcome) -> PromotionState:
        """Accept one contiguous stage outcome and stop permanently on failure."""
        if self.stopped:
            raise GpuSearchError("promotion is stopped")
        if len(self.completed) == len(LADDER) or outcome.stage is not LADDER[len(self.completed)]:
            raise GpuSearchError("promotion stages must be contiguous and ordered")
        if outcome.failure is None and outcome.stage in (Fidelity.MICRO, Fidelity.REPRESENTATIVE, Fidelity.FULL_TUNING):
            admission = outcome.timing_admission
            if outcome.verification_report_id is None or admission is None:
                raise GpuSearchError("verification must pass before timing")
            if admission.verification_report_id != outcome.verification_report_id or admission.backend_id != outcome.identity.backend_id:
                raise GpuSearchError("verification report or backend mismatch")
        return PromotionState(self.completed + (outcome.stage,), outcome.failure is not None)
