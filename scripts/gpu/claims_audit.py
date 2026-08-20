from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from reporting_core import EvidenceError, canonical_bytes, ledger_data, load_index, markdown, report_data, sha256


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit Task27 report claims against raw evidence.")
    parser.add_argument("report", type=Path)
    arguments = parser.parse_args(argv)
    report_dir = arguments.report
    try:
        report = json.loads((report_dir / "final-report.json").read_text(encoding="utf-8"))
        ledger = json.loads((report_dir / "claim-ledger.json").read_text(encoding="utf-8"))
        if not isinstance(report, dict) or not isinstance(ledger, dict):
            raise EvidenceError("report and ledger must be objects")
        index = load_index(Path(str(report["evidence_root"])))
        for entry in report.get("evidence_index", []):
            if not isinstance(entry, dict) or sha256(Path(str(entry["path"]))) != entry.get("sha256"):
                raise EvidenceError("evidence hash mismatch")
        expected = report_data(index)
        expected_ledger = ledger_data(expected)
        expected["claim_ledger_sha256"] = hashlib.sha256(canonical_bytes(expected_ledger)).hexdigest()
        markdown_path = report_dir / "final-report.md"
        expected_markdown = markdown(expected, expected_ledger)
        if markdown_path.read_text(encoding="utf-8") != expected_markdown:
            raise EvidenceError("unledgered claim or altered report Markdown")
        expected["markdown_sha256"] = sha256(markdown_path)
        if report != expected:
            raise EvidenceError("report does not reproduce raw evidence")
        if canonical_bytes(ledger) != canonical_bytes(expected_ledger):
            raise EvidenceError("claim ledger does not reproduce raw evidence")
        if report.get("failed_commands") != expected["failed_commands"]:
            raise EvidenceError("failed command omission or alteration")
        print("claims audit: approved")
        return 0
    except (EvidenceError, KeyError, OSError, json.JSONDecodeError) as error:
        print(f"claims audit: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
