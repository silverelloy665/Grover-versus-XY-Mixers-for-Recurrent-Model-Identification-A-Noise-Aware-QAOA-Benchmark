"""CP-17.1 reproducible entry point for workbook, circuit atlas, and ZIP bundle."""

from __future__ import annotations

import json
from pathlib import Path

from qaoa_model_selection.reporting.build_cp17_1_deliverables import (
    build_all_cp17_1_deliverables,
)


def main() -> None:
    """Build all CP-17.1 deliverables offline without executing any quantum/optimizer runs."""
    repo_root = Path(__file__).resolve().parents[1]
    summary = build_all_cp17_1_deliverables(repo_root)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
