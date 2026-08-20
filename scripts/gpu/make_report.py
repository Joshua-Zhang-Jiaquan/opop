from __future__ import annotations

import argparse
import sys
from pathlib import Path

from reporting_core import EvidenceError, canonical_bytes, ledger_data, load_index, markdown, report_data, sha256


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the Task27 evidence-bound report.")
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    arguments = parser.parse_args(argv)
    try:
        report = report_data(load_index(arguments.artifacts))
        ledger = ledger_data(report)
    except EvidenceError as error:
        print(str(error), file=sys.stderr)
        return 1
    arguments.out.mkdir(parents=True, exist_ok=True)
    report_path = arguments.out / "final-report.json"
    ledger_path = arguments.out / "claim-ledger.json"
    markdown_path = arguments.out / "final-report.md"
    report["claim_ledger_sha256"] = hashlib_sha256(canonical_bytes(ledger))
    markdown_text = markdown(report, ledger)
    ledger_path.write_bytes(canonical_bytes(ledger))
    markdown_path.write_text(markdown_text, encoding="utf-8")
    report["markdown_sha256"] = sha256(markdown_path)
    report_path.write_bytes(canonical_bytes(report))
    print(report_path)
    return 0


def hashlib_sha256(value: bytes) -> str:
    import hashlib

    return hashlib.sha256(value).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
