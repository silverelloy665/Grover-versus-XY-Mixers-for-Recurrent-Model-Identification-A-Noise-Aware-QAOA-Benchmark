"""CP-20 executable entry point: integrated synthesis and independent audit."""

from __future__ import annotations

import json
from pathlib import Path

from qaoa_model_selection.simulation.cp20_independent_audit import (
    run_cp20_independent_reproducibility_audit,
)
from qaoa_model_selection.simulation.cp20_synthesis import (
    CP20_RESULTS_DIR_REL,
    CP20_SCHEMA_VERSION,
    _write_json,
    run_cp20_synthesis,
)


def main() -> None:
    """Execute strictly offline CP-20 synthesis, workbook export, and audit."""
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / CP20_RESULTS_DIR_REL

    syn = run_cp20_synthesis(repo_root=repo_root, write_outputs=True)
    indep = run_cp20_independent_reproducibility_audit(repo_root=repo_root)

    sha_map = dict(syn["sha_manifest"])
    sha_map[f"{CP20_RESULTS_DIR_REL}/cp20_independent_reproducibility_audit.json"] = _write_json(
        out_dir / "cp20_independent_reproducibility_audit.json",
        indep,
    )

    val = {
        "schema_version": CP20_SCHEMA_VERSION,
        "all_passed": bool(
            syn["provenance"]["git"]["all_expected_ancestors_verified"]
            and syn["provenance"]["excel_lock_file_untouched"]
            and syn["cross_plan"]["plan_a_nested_in_plan_b_held_out"]
            and indep["all_passed"]
        ),
        "independent_audit_passed": bool(indep["all_passed"]),
        "plan_a_nested_in_plan_b": bool(syn["cross_plan"]["plan_a_nested_in_plan_b_held_out"]),
        "aer_or_qpu_executed": False,
        "optimization_executed": False,
    }
    sha_map[f"{CP20_RESULTS_DIR_REL}/cp20_validation_report.json"] = _write_json(
        out_dir / "cp20_validation_report.json", val
    )
    _write_json(
        out_dir / "cp20_artifact_checksums.json",
        {"schema_version": CP20_SCHEMA_VERSION, "sha256": sha_map},
    )

    print(
        json.dumps(
            {
                "validation": val,
                "independent_audit": indep,
                "hw_note": syn["hw_summary"]["cp11_2_matched_validation_note"],
                "h2_cross_plan": syn["cross_plan"]["h2_cross_plan"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()