from __future__ import annotations

import hashlib
import json

import pytest

from opop.gpu.contracts import GpuContractError, PortfolioId
from opop.gpu.runtime.dispatch import Architecture, GpuResourceAdapter, Target, decode_portfolio, encode_portfolio, optimize_portfolio

from .test_dispatch import _digest, _evidence, _rule, _shape


def _recomputed(encoded: bytes, mutate) -> bytes:
    envelope = json.loads(encoded)
    mutate(envelope["payload"])
    raw = json.dumps(envelope["payload"], allow_nan=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    envelope["digest"] = hashlib.sha256(raw).hexdigest()
    return json.dumps(envelope, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _embedded(payload, name: str, mutate) -> None:
    contract = json.loads(payload["bindings"][0][name])
    mutate(contract["payload"])
    payload["bindings"][0][name] = json.dumps(contract, separators=(",", ":"), sort_keys=True)


def _source_drift(payload) -> None:
    _embedded(payload, "candidate", lambda candidate: candidate.update({"source_id": str(_digest("9"))}))


def _range_drift(payload) -> None:
    contract = json.loads(payload["portfolio"])
    contract["payload"]["rules"][0]["shape_ranges"][0]["unknown"] = "field"
    payload["portfolio"] = json.dumps(contract, separators=(",", ":"), sort_keys=True)


def _fallback_drift(payload) -> None:
    contract = json.loads(payload["portfolio"])
    contract["payload"]["reference_fallback"] = {"candidate_id": "reference.sdpa"}
    payload["portfolio"] = json.dumps(contract, separators=(",", ":"), sort_keys=True)


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda payload: payload["target"].update({"unknown": "field"}), id="target"),
        pytest.param(lambda payload: payload["bindings"][0].update({"unknown": "field"}), id="binding"),
        pytest.param(lambda payload: _embedded(payload, "candidate", lambda candidate: candidate["schedule"]["launch"].update({"unknown": "field"})), id="candidate-launch"),
        pytest.param(lambda payload: _embedded(payload, "environment", lambda environment: environment["capabilities"][0].update({"unknown": "field"})), id="environment-capability"),
        pytest.param(lambda payload: _embedded(payload, "report", lambda report: report["checks"][0].update({"unknown": "field"})), id="report-check"),
        pytest.param(_range_drift, id="shape-range"),
        pytest.param(_fallback_drift, id="fallback"),
        pytest.param(lambda payload: payload["bindings"][0]["source_record"].update({"unknown": "field"}), id="source-record"),
        pytest.param(lambda payload: payload["bindings"][0]["admission"].update({"unknown": "field"}), id="admission"),
        pytest.param(_source_drift, id="candidate-source"),
        pytest.param(lambda payload: payload["bindings"][0]["admission"].update({"baseline_binary_id": str(_digest("9"))}), id="admission-baseline"),
    ],
)
def test_portfolio_decoder_rejects_digest_recomputed_nested_schema_and_admission_drift(mutate) -> None:
    # Given a genuine sealed portfolio and a hostile edit with a recomputed outer digest.
    evidence = _evidence("candidate.hostile")
    portfolio = optimize_portfolio(PortfolioId("portfolio.hostile"), Target(Architecture.ADA_SM89, 89), (_shape(1),), (_rule("rule.hostile", evidence, 1, 8),), GpuResourceAdapter())

    # When an unrecognized nested field, source-bound candidate, or admission baseline changes.
    hostile = _recomputed(encode_portfolio(portfolio), mutate)

    # Then canonical replay rejects the nested payload rather than trusting its outer digest.
    with pytest.raises((GpuContractError, ValueError)):
        decode_portfolio(hostile)
