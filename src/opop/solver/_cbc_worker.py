"""CBC watchdog worker: child-process half of the CBC subprocess watchdog.

Reads a JSON solve request from stdin, solves it through the real PuLP/CBC path
(:meth:`opop.solver.cbc.CbcKernel._solve_direct`), and prints a single JSON
result line to stdout. The PARENT process owns the wall-clock budget: if CBC
hangs past ``time_limit`` + grace, the parent kills this process's whole tree
and reports a censored trace — so this worker carries no watchdog of its own,
and a hung CBC binary can never hang the caller.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from opop.model.ir import (
    MILP,
    ConstraintSense,
    LinearConstraint,
    Objective,
    ObjSense,
    Variable,
    VarType,
)
from opop.model.state import Phi

__all__ = ["decode_ir", "encode_ir", "main"]


def encode_ir(ir: MILP) -> dict[str, Any]:
    """JSON-safe encoding of the linear part of ``ir`` (all CbcKernel consumes)."""
    return {
        "name": ir.name,
        "variables": [
            {
                "name": var.name,
                "vtype": var.vtype.value,
                "lower": float(var.lower),
                "upper": float(var.upper),
            }
            for var in ir.variables
        ],
        "constraints": [
            {
                "name": con.name,
                "coeffs": {name: float(coeff) for name, coeff in con.coeffs.items()},
                "sense": con.sense.value,
                "rhs": float(con.rhs),
            }
            for con in ir.constraints
        ],
        "objective": {
            "coeffs": {
                name: float(coeff) for name, coeff in ir.objective.coeffs.items()
            },
            "sense": ir.objective.sense.value,
            "offset": float(ir.objective.offset),
        },
    }


def decode_ir(doc: dict[str, Any]) -> MILP:
    """Rebuild the linear MILP from :func:`encode_ir`'s document (fail-closed)."""
    objective = doc["objective"]
    return MILP(
        name=str(doc["name"]),
        variables=tuple(
            Variable(
                name=str(item["name"]),
                vtype=VarType(item["vtype"]),
                lower=float(item["lower"]),
                upper=float(item["upper"]),
            )
            for item in doc["variables"]
        ),
        constraints=tuple(
            LinearConstraint(
                name=str(item["name"]),
                coeffs={
                    str(name): float(coeff) for name, coeff in item["coeffs"].items()
                },
                sense=ConstraintSense(item["sense"]),
                rhs=float(item["rhs"]),
            )
            for item in doc["constraints"]
        ),
        objective=Objective(
            coeffs={
                str(name): float(coeff)
                for name, coeff in objective["coeffs"].items()
            },
            sense=ObjSense(objective["sense"]),
            offset=float(objective["offset"]),
        ),
    )


def main() -> int:
    request = json.load(sys.stdin)
    from opop.solver.cbc import CbcKernel

    trace = CbcKernel()._solve_direct(
        decode_ir(request["ir"]),
        Phi(p={str(key): float(value) for key, value in request["phi_p"].items()}),
        time_limit=float(request["time_limit"]),
        memory_limit_mb=int(request["memory_limit_mb"]),
        seed=int(request["seed"]),
    )
    json.dump(
        {
            "primal": trace.primal_bound_series[-1],
            "status": trace.status,
            "censored": trace.censored,
            "time": trace.time_series[-1],
        },
        sys.stdout,
        allow_nan=True,
    )
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
