"""Offline runner to build CP-21 figures, DOCX manuscript, and deliverable audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qaoa_model_selection.simulation.cp21_manuscript_tools import (
    CP21_DIR_REL,
    audit_cp21_manuscript_deliverables,
    extract_frozen_policy_activity_table,
    extract_group_paired_differences,
    generate_cp21_figures,
    render_markdown_to_docx,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CP-21 figures, DOCX, and audit.")
    parser.add_argument(
        "--stage",
        choices=("figures", "full"),
        default="full",
        help="Run figure+table extraction only, or full DOCX + audit.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    cp21_dir = repo_root / CP21_DIR_REL
    cp21_dir.mkdir(parents=True, exist_ok=True)

    fig_hashes = generate_cp21_figures(repo_root)
    diffs = extract_group_paired_differences(repo_root)
    policy_tbl = extract_frozen_policy_activity_table(repo_root)
    (cp21_dir / "cp21_group_paired_differences.json").write_text(
        json.dumps(diffs, indent=2) + "\n",
        encoding="utf-8",
    )
    (cp21_dir / "cp21_policy_activity_table.json").write_text(
        json.dumps(policy_tbl, indent=2) + "\n",
        encoding="utf-8",
    )

    if args.stage == "figures":
        print(json.dumps({"figures": fig_hashes, "plan_a_diff_rows": len(diffs["plan_a_paired_diffs"]), "plan_b_diff_rows": len(diffs["plan_b_paired_diffs"])}, indent=2))
        return

    md_path = cp21_dir / "cp21_full_manuscript.md"
    docx_sha = render_markdown_to_docx(md_path, cp21_dir / "cp21_full_manuscript.docx", repo_root)
    audit = audit_cp21_manuscript_deliverables(repo_root)
    audit["docx_sha256"] = docx_sha
    audit["figure_sha256"] = fig_hashes
    (cp21_dir / "cp21_manuscript_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, indent=2))
    if not audit["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
