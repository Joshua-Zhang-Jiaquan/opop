"""OPOP CLI entry point.

Every subcommand returns an integer exit code and :func:`main` propagates it,
so ``opop <cmd>`` failing is visible to the shell (non-zero) instead of being
silently swallowed.

Two isolated domain namespaces (plan task 34): ``opop coip ...`` (the CO/IP
formulation-and-search domain) and ``opop gpu ...`` (the isolated GPU optimizer
domain). Each lazily imports ONLY its own domain, so a GPU capability query never
loads the CO/IP search stack and vice-versa. The legacy top-level ``run`` /
``replay`` / ``bench`` commands remain for backward compatibility.
"""

import argparse
import json
import sys


def _run_command(args: argparse.Namespace) -> int:
    from opop.run import main as run_main

    return run_main(["--config", args.config, "--out", args.out])


def _replay_command(args: argparse.Namespace) -> int:
    from opop.replay import main as replay_main

    argv = ["--run", str(args.run)]
    if args.strict:
        argv.append("--strict")
    return replay_main(argv)


def _bench_command(args: argparse.Namespace) -> int:
    del args
    # A dedicated bench runner is not wired yet; return a distinct non-zero code
    # (rather than printing and exiting 0) so the shell sees it as a failure.
    print("bench: not implemented", file=sys.stderr)
    return 2


# ---------------------------------------------------------------------------
# CO/IP domain namespace (lazy-imports only the CO/IP stack)
# ---------------------------------------------------------------------------
def _coip_run_command(args: argparse.Namespace) -> int:
    from opop.run import main as run_main

    return run_main(["--config", args.config, "--out", args.out])


def _coip_replay_command(args: argparse.Namespace) -> int:
    from opop.replay import main as replay_main

    argv = ["--run", str(args.run)]
    if args.strict:
        argv.append("--strict")
    return replay_main(argv)


def _coip_matrix_command(args: argparse.Namespace) -> int:
    from opop.experiments.driver import main as driver_main

    argv = ["--out", str(args.out), "--split", args.split, "--runner", args.runner]
    if args.instances is not None:
        argv += ["--instances", str(args.instances)]
    if args.one_shot_final:
        argv.append("--one-shot-final")
    return driver_main(argv)


def _coip_audit_leakage_command(args: argparse.Namespace) -> int:
    from opop.bench.audit_leakage import main as audit_main

    return audit_main(["--run", str(args.run), "--registry", str(args.registry)])


def _coip_theses_command(args: argparse.Namespace) -> int:
    from opop.eval.theses import main as theses_main

    argv = ["--results", str(args.results), "--out", str(args.out)]
    if args.one_shot_final:
        argv.append("--one-shot-final")
    return theses_main(argv)


# ---------------------------------------------------------------------------
# GPU domain namespace (lazy-imports only the GPU stack)
# ---------------------------------------------------------------------------
def _probe_gpu_capability() -> dict[str, object]:
    """Probe torch/CUDA capability without requiring a GPU (typed state).

    Reports whether torch imports, whether CUDA is available, and the device /
    compute capability when present. A missing GPU is a valid, reported state —
    never an exception.
    """
    report: dict[str, object] = {
        "torch_available": False,
        "cuda_available": False,
        "device": None,
        "compute_capability": None,
    }
    try:
        import torch
    except Exception as exc:  # noqa: BLE001 - capability probe must not crash
        report["error"] = f"{type(exc).__name__}: {exc}"
        return report
    report["torch_available"] = True
    report["torch_version"] = torch.__version__
    try:
        cuda_available = bool(torch.cuda.is_available())
        report["cuda_available"] = cuda_available
        if cuda_available:
            report["device"] = torch.cuda.get_device_name(0)
            report["compute_capability"] = list(torch.cuda.get_device_capability(0))
    except Exception as exc:  # noqa: BLE001 - capability probe must not crash
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report


def _gpu_capability_command(args: argparse.Namespace) -> int:
    del args
    report = _probe_gpu_capability()
    print(json.dumps(report, indent=2, sort_keys=True))
    # A capability query succeeds whether or not a GPU is present; the state is
    # in the output. Exit 0 signals the query ran.
    return 0


def _add_run_subparser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("run", help="execute a CO/IP search run")
    p.add_argument("--config", required=True, help="path to a run config (.yaml/.json)")
    p.add_argument("--out", required=True, help="output run directory")
    p.set_defaults(func=_run_command)


def _add_replay_subparser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("replay", help="replay a previous run")
    p.add_argument(
        "--run", required=True, help="run directory containing repro_manifest.json + instance.json"
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="verify the replay reproduces the original incumbent + n_accepted",
    )
    p.set_defaults(func=_replay_command)


def _add_bench_subparser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("bench", help="run benchmarks")
    p.set_defaults(func=_bench_command)


def _add_coip_subparser(subparsers: argparse._SubParsersAction) -> None:
    coip = subparsers.add_parser("coip", help="CO/IP formulation-and-search domain")
    coip_sub = coip.add_subparsers(dest="coip_command")

    run_p = coip_sub.add_parser("run", help="execute a CO/IP search run")
    run_p.add_argument("--config", required=True, help="path to a run config (.yaml/.json)")
    run_p.add_argument("--out", required=True, help="output run directory")
    run_p.set_defaults(func=_coip_run_command)

    replay_p = coip_sub.add_parser("replay", help="replay a previous CO/IP run")
    replay_p.add_argument("--run", required=True, help="run directory to replay")
    replay_p.add_argument("--strict", action="store_true", help="verify reproduction")
    replay_p.set_defaults(func=_coip_replay_command)

    matrix_p = coip_sub.add_parser("matrix", help="run the CO/IP experiment matrix")
    matrix_p.add_argument("--out", required=True, help="output run directory")
    matrix_p.add_argument("--split", default="dev", help="dataset split")
    matrix_p.add_argument("--runner", default="local", help="runner kind (local/dry-run)")
    matrix_p.add_argument("--instances", type=int, default=None, help="instance cap")
    matrix_p.add_argument(
        "--one-shot-final", action="store_true", help="permit a held-out split (final eval)"
    )
    matrix_p.set_defaults(func=_coip_matrix_command)

    audit_p = coip_sub.add_parser("audit-leakage", help="audit a run for held-out leakage")
    audit_p.add_argument("--run", required=True, help="run directory to audit")
    audit_p.add_argument("--registry", required=True, help="path to registry.yaml")
    audit_p.set_defaults(func=_coip_audit_leakage_command)

    theses_p = coip_sub.add_parser("theses", help="evaluate T1-T4 from results")
    theses_p.add_argument("--results", required=True, help="results file or run directory")
    theses_p.add_argument("--out", default="thesis_report.json", help="output report path")
    theses_p.add_argument(
        "--one-shot-final", action="store_true", help="mark the evaluation as one-shot final"
    )
    theses_p.set_defaults(func=_coip_theses_command)


def _add_gpu_subparser(subparsers: argparse._SubParsersAction) -> None:
    gpu = subparsers.add_parser("gpu", help="isolated GPU optimizer domain")
    gpu_sub = gpu.add_subparsers(dest="gpu_command")

    cap_p = gpu_sub.add_parser("capability", help="report GPU/torch/CUDA capability state")
    cap_p.set_defaults(func=_gpu_capability_command)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="opop", description="OPOP: CO/IP formulation-and-search engine"
    )
    sub = parser.add_subparsers(dest="command")
    _add_run_subparser(sub)
    _add_replay_subparser(sub)
    _add_bench_subparser(sub)
    _add_coip_subparser(sub)
    _add_gpu_subparser(sub)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if hasattr(args, "func"):
        return args.func(args)
    print("OPOP CLI — use: opop {run,replay,bench,coip,gpu}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
