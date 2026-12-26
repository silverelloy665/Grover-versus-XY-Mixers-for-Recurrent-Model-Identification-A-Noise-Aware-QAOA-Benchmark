"""CP-17.2 independent audit and verified deliverable generator entry point."""

from __future__ import annotations

import json
from pathlib import Path

from qaoa_model_selection.reporting.audit_cp17_2 import (
    execute_cp17_2_audit_and_verify,
)


def main() -> None:
    """Run all offline CP-17.2 audits and write verified deliverables under reports/cp17_2_verified/."""
    repo_root = Path(__file__).resolve().parents[1]
    report = execute_cp17_2_audit_and_verify(repo_root)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
