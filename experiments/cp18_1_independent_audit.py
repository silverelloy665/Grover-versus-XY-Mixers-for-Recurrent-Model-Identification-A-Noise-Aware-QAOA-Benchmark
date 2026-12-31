"""CP-18.1 executable entry point: independent audit of CP-18 Plan B Aer results."""

from __future__ import annotations

import json
from pathlib import Path

from qaoa_model_selection.simulation.cp18_1_audit import run_cp18_1_independent_audit


def main() -> None:
    """Run the strictly offline CP-18.1 raw-count, QPY, noise, and ledger audit."""
    repo_root = Path(__file__).resolve().parents[1]
    res = run_cp18_1_independent_audit(repo_root=repo_root, write_outputs=True)
    print(
        json.dumps(
            {
                "validation_report": res["validation_report"],
                "smoke_test_accounting": res["smoke_test_accounting"]["accounting_table"],
                "wall_time_reconciliation": res["resource_ledger_reconciliation"]["wall_time_reconciliation"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()