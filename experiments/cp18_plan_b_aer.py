"""CP-18 executable entry point: Plan B Level B frozen-policy Aer noise evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from qaoa_model_selection.simulation.cp18_plan_b_aer import run_cp18_plan_b_aer


def main() -> None:
    """Run all 675 Plan B circuits x 10 Aer seeds (6,750 density-matrix runs = 13,824,000 shots)."""
    repo_root = Path(__file__).resolve().parents[1]
    result = run_cp18_plan_b_aer(repo_root=repo_root, write_outputs=True)
    summary = {
        "validation_passed": result["validation_report"]["all_passed"],
        "resource_ledger": result["resource_ledger"],
        "train_vs_held_out_summary": result["train_vs_held_out_summary"]["strata_by_split_encoding_depth"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
