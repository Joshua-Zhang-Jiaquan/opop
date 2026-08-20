# /// script
# requires-python = ">=3.12"
# ///
"""Capture and verify the immutable pre-GPU OPOP CO/IP contract."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
FIXTURE = REPO / "tests" / "gpu" / "fixtures" / "coip-contract-v1.json"
sys.path.insert(0, str(SRC))

type JsonScalar = None | bool | int | float | str
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]
type JsonObject = dict[str, JsonValue]


class ContractError(RuntimeError):
    pass


def _canonical_bytes(value: JsonValue) -> bytes:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_digest(path: Path) -> str:
    if not path.is_file():
        raise ContractError(f"required baseline file is missing: {path.relative_to(REPO).as_posix()}")
    return _digest(path.read_bytes())


def _load_object(path: Path) -> JsonObject:
    value: JsonValue = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ContractError(f"expected a JSON object: {path}")
    return value


def _representative_json() -> JsonObject:
    from opop.model.ir import (
        MILP,
        ConstraintSense,
        LinearConstraint,
        Objective,
        ObjSense,
        Variable,
        VarType,
    )
    from opop.model.state import Delta, DeltaClass, Phi

    phi = Phi(
        m="extended",
        v="binary",
        c="cover",
        d="benders",
        h=2,
        p={"limits/gap": 0.01, "randomization/randomseedshift": 0.0},
        s=3,
        rho={"semantic": 0.95},
    )
    delta = Delta(
        target="capacity strengthening",
        before_fragment="candidate-v1",
        after_fragment="candidate-v2",
        declared_class=DeltaClass.B,
    )
    milp = MILP(
        name="baseline_knapsack",
        variables=(
            Variable("x", VarType.BINARY, 0.0, 1.0),
            Variable("y", VarType.BINARY, 0.0, 1.0),
        ),
        constraints=(
            LinearConstraint(
                "capacity", {"x": 2.0, "y": 1.0}, ConstraintSense.LE, 2.0
            ),
        ),
        objective=Objective({"x": 3.0, "y": 2.0}, ObjSense.MAXIMIZE, 0.0),
        index_sets={"ITEMS": ("x", "y")},
        metadata={"family": "knapsack"},
    )
    return {
        "phi": phi.to_flat_dict(),
        "delta": {
            "target": delta.target,
            "before_fragment": delta.before_fragment,
            "after_fragment": delta.after_fragment,
            "declared_class": delta.declared_class.value,
        },
        "milp": {
            "name": milp.name,
            "variables": [
                {
                    "name": variable.name,
                    "vtype": variable.vtype.value.lower(),
                    "lower": variable.lower,
                    "upper": variable.upper,
                }
                for variable in milp.variables
            ],
            "constraints": [
                {
                    "name": constraint.name,
                    "coeffs": constraint.coeffs,
                    "sense": constraint.sense.value,
                    "rhs": constraint.rhs,
                }
                for constraint in milp.constraints
            ],
            "objective": {
                "coeffs": milp.objective.coeffs,
                "sense": milp.objective.sense.value,
                "offset": milp.objective.offset,
            },
            "index_sets": {name: list(items) for name, items in milp.index_sets.items()},
            "metadata": milp.metadata,
            "quadratic": None,
        },
    }


def _test_contract() -> JsonObject:
    hashes: dict[str, JsonValue] = {}
    test_count = 0
    for path in sorted((REPO / "tests").rglob("*.py")):
        relative = path.relative_to(REPO)
        if relative.parts[:2] == ("tests", "gpu"):
            continue
        source = path.read_text(encoding="utf-8")
        hashes[relative.as_posix()] = _digest(source.encode())
        tree = ast.parse(source, filename=str(relative))
        test_count += sum(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test_")
            for node in ast.walk(tree)
        )
    return {"file_count": len(hashes), "test_function_count": test_count, "hashes": hashes}


def _snapshot() -> JsonObject:
    import opop

    fixture = _load_object(FIXTURE)
    tracked = fixture.get("tracked_files")
    expected_artifacts = fixture.get("representative_json")
    if not isinstance(tracked, list):
        raise ContractError("fixture tracked_files must be a list of paths")
    tracked_files: list[str] = []
    for item in tracked:
        if not isinstance(item, str):
            raise ContractError("fixture tracked_files must contain only paths")
        tracked_files.append(item)
    artifacts = _representative_json()
    if expected_artifacts != artifacts:
        raise ContractError("representative Phi/Delta/MILP JSON differs from contract fixture")
    exports: list[JsonValue] = list(opop.__all__)
    public_api: JsonObject = {"version": opop.__version__, "exports": exports}
    public_api["sha256"] = _digest(_canonical_bytes(public_api))
    file_hashes: dict[str, JsonValue] = {
        path: _file_digest(REPO / path) for path in tracked_files
    }
    snapshot: JsonObject = {
        "schema_version": 1,
        "fixture": {
            "path": FIXTURE.relative_to(REPO).as_posix(),
            "sha256": _file_digest(FIXTURE),
        },
        "dependency_lock": {
            "path": "requirements.txt",
            "sha256": _file_digest(REPO / "requirements.txt"),
        },
        "public_api": public_api,
        "representative_json": artifacts,
        "representative_json_sha256": _digest(_canonical_bytes(artifacts)),
        "tracked_files": file_hashes,
        "preexisting_tests": _test_contract(),
    }
    snapshot["snapshot_sha256"] = _digest(_canonical_bytes(snapshot))
    return snapshot


def _write_report(report: JsonObject) -> None:
    print(json.dumps(report, ensure_ascii=True, sort_keys=True))


def _capture(path: Path) -> int:
    snapshot = _snapshot()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_report({"captured": True, "manifest": str(path), "snapshot_sha256": snapshot["snapshot_sha256"]})
    return 0


def _verify(path: Path) -> int:
    expected = _load_object(path)
    actual = _snapshot()
    if expected == actual:
        _write_report({"preserved": True, "status": "preserved", "manifest": str(path)})
        return 0
    mismatch_keys = set(expected) ^ set(actual)
    mismatch_keys.update(
        key for key in expected.keys() & actual.keys() if expected[key] != actual[key]
    )
    mismatches: list[JsonValue] = []
    mismatches.extend(sorted(mismatch_keys))
    _write_report({"preserved": False, "status": "contract_mismatch", "mismatches": mismatches})
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture")
    capture.add_argument("--out", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "capture":
            return _capture(args.out)
        return _verify(args.manifest)
    except (ContractError, OSError, json.JSONDecodeError) as error:
        _write_report({"preserved": False, "status": "contract_mismatch", "error": str(error)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
