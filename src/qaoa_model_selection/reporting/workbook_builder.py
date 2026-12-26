"""Comprehensive 20-worksheet Excel research workbook builder (CP-17.1).

Extracts all verified experimental results, mathematical references, calibration
snapshots, statistical audits, optimization restarts, H6 candidate scores,
frozen policies, resource ledgers, and quantum circuit diagram references into
``reports/Grover_vs_XY_Mixers_Complete_Research_Results.xlsx``.

Strictly offline: reads only immutable committed repository artifacts and CP-17.1
manifest files. Zero new COBYLA, Aer, Runtime, or QPU calls are performed.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
from openpyxl.chart import BarChart, Reference
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.worksheet.worksheet import Worksheet
from PIL import Image as PILImage
from qiskit import QuantumCircuit, qpy

from qaoa_model_selection.circuits.cost_layers import build_cost_layer
from qaoa_model_selection.circuits.mixers import build_mixer
from qaoa_model_selection.circuits.preparation import build_initial_state_circuit
from qaoa_model_selection.circuits.qaoa import build_qaoa_circuit
from qaoa_model_selection.dynamics.candidate_models import default_candidate_library
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.optimisation.exact_solver import (
    solve_dynamic_programming,
    solve_exhaustive,
)
from qaoa_model_selection.reporting.artifact_inventory import compute_file_sha256

# Cohesive academic palette (light ivory canvas, charcoal ink, subtle sage & terracotta accents).
FILL_BANNER = PatternFill("solid", fgColor="4F6F52")
FILL_SUBBANNER = PatternFill("solid", fgColor="FAF8F4")
FILL_SECTION = PatternFill("solid", fgColor="E7EFE8")
FILL_WARN = PatternFill("solid", fgColor="F7EAE6")
FILL_HEADER = PatternFill("solid", fgColor="354A38")
FILL_STRIPE = PatternFill("solid", fgColor="F7F5F0")
FILL_WHITE = PatternFill("solid", fgColor="FFFFFF")

FONT_TITLE = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
FONT_SUBTITLE = Font(name="Calibri", size=10, italic=True, color="4B524E")
FONT_SECTION = Font(name="Calibri", size=11, bold=True, color="1F2421")
FONT_HEADER = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
FONT_BODY = Font(name="Calibri", size=10, color="1F2421")
FONT_BOLD = Font(name="Calibri", size=10, bold=True, color="1F2421")
FONT_LINK = Font(name="Calibri", size=10, underline="single", color="2E5B4E")
FONT_WARN = Font(name="Calibri", size=10, bold=True, color="9E3D26")

THIN_BORDER = Border(
    left=Side(style="thin", color="D7D2C7"),
    right=Side(style="thin", color="D7D2C7"),
    top=Side(style="thin", color="D7D2C7"),
    bottom=Side(style="thin", color="D7D2C7"),
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _excel_safe(value: Any) -> Any:
    """Convert lists/dicts/NumPy scalars into clean Excel-serializable cell values."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if np.isnan(fval) or np.isinf(fval):
            return str(fval)
        return fval
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, separators=(",", ":"))
    return str(value)


def _style_banner(
    ws: Worksheet,
    title: str,
    subtitle: str,
    max_col: int = 10,
) -> int:
    """Add polished academic banner and return the next free row index."""
    ws.views.sheetView[0].showGridLines = True
    end_col = get_column_letter(max(max_col, 4))
    ws.merge_cells(f"A1:{end_col}1")
    ws.merge_cells(f"A2:{end_col}2")

    c1 = ws["A1"]
    c1.value = title
    c1.font = FONT_TITLE
    c1.fill = FILL_BANNER
    c1.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 28

    c2 = ws["A2"]
    c2.value = subtitle
    c2.font = FONT_SUBTITLE
    c2.fill = FILL_SUBBANNER
    c2.alignment = Alignment(horizontal="left", vertical="center", indent=1, wrap_text=True)
    ws.row_dimensions[2].height = 20
    return 4


def _write_section_heading(ws: Worksheet, row: int, text: str, span_cols: int = 8, warn: bool = False) -> int:
    end_col = get_column_letter(max(span_cols, 3))
    ws.merge_cells(f"A{row}:{end_col}{row}")
    cell = ws.cell(row=row, column=1, value=text)
    cell.font = FONT_WARN if warn else FONT_SECTION
    cell.fill = FILL_WARN if warn else FILL_SECTION
    cell.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[row].height = 22
    return row + 1


def _guess_number_format(col_name: str, sample_val: Any) -> str | None:
    if isinstance(sample_val, bool):
        return None
    if isinstance(sample_val, int):
        return "#,##0"
    if isinstance(sample_val, float):
        lower = col_name.lower()
        if "p_value" in lower or "holm" in lower or "gap" in lower or "tvd" in lower:
            return "0.000000"
        if "prob" in lower or "feas" in lower or "invalid" in lower or "error" in lower or "std" in lower or "norm" in lower:
            return "0.000000"
        if "duration" in lower or "wall" in lower or "t1" in lower or "t2" in lower:
            return "0.0000"
        return "0.000000"
    return None


def _write_table(
    ws: Worksheet,
    start_row: int,
    headers: list[str],
    rows: list[list[Any]],
    *,
    table_name: str | None = None,
    freeze_pane: str | None = None,
    max_col_width: int = 44,
    min_num_width: int = 11,
    wrap_long_text: bool = False,
    start_col: int = 1,
) -> int:
    """Write formatted table with optional Excel Table object and return next empty row."""
    n_cols = len(headers)
    for c_offset, h in enumerate(headers):
        cell = ws.cell(row=start_row, column=start_col + c_offset, value=h)
        cell.font = FONT_HEADER
        cell.fill = FILL_HEADER
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER
    ws.row_dimensions[start_row].height = 26 if wrap_long_text else 24

    col_widths = [max(len(str(h)) + 3, min_num_width) for h in headers]

    for r_offset, row_vals in enumerate(rows, start=1):
        curr_row = start_row + r_offset
        row_fill = FILL_STRIPE if r_offset % 2 == 1 else FILL_WHITE
        max_wrapped_lines = 1
        for c_offset in range(n_cols):
            raw_v = row_vals[c_offset] if c_offset < len(row_vals) else None
            val = _excel_safe(raw_v)
            cell = ws.cell(row=curr_row, column=start_col + c_offset, value=val)
            cell.font = FONT_BODY
            cell.fill = row_fill
            cell.border = THIN_BORDER
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                cell.alignment = Alignment(horizontal="right", vertical="center")
                num_fmt = _guess_number_format(headers[c_offset], val)
                if num_fmt:
                    cell.number_format = num_fmt
                col_widths[c_offset] = max(col_widths[c_offset], max(16 if isinstance(val, float) else 12, min_num_width))
            else:
                s_val = "" if val is None else str(val)
                s_len = len(s_val.splitlines()[0]) if s_val else 0
                if s_val:
                    col_widths[c_offset] = max(col_widths[c_offset], min(s_len + 3, max_col_width))
                will_wrap = wrap_long_text and (s_len > max_col_width - 2 or "\n" in s_val)
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=will_wrap)
                if will_wrap:
                    est_w = max(col_widths[c_offset], 20)
                    max_wrapped_lines = max(max_wrapped_lines, max(1, (len(s_val) + est_w - 1) // est_w))
        if wrap_long_text and max_wrapped_lines > 1:
            ws.row_dimensions[curr_row].height = min(130.0, 14.5 * max_wrapped_lines + 6.0)

    for c_offset, w in enumerate(col_widths):
        col_letter = get_column_letter(start_col + c_offset)
        existing = ws.column_dimensions[col_letter].width or 0
        ws.column_dimensions[col_letter].width = max(existing, min(w, max_col_width))

    end_row = start_row + max(len(rows), 1)
    if len(rows) == 0:
        for c_offset in range(n_cols):
            ws.cell(row=end_row, column=start_col + c_offset, value=None)

    if table_name:
        ref = f"{get_column_letter(start_col)}{start_row}:{get_column_letter(start_col + n_cols - 1)}{end_row}"
        tbl = Table(displayName=table_name, ref=ref)
        tbl.tableStyleInfo = TableStyleInfo(
            name="TableStyleMedium2",
            showFirstColumn=False,
            showLastColumn=False,
            showRowStripes=True,
            showColumnStripes=False,
        )
        ws.add_table(tbl)

    if freeze_pane:
        ws.freeze_panes = freeze_pane

    return end_row + 2


def build_research_workbook(
    repo_root: Path,
    provenance_report: dict[str, Any],
    artifact_inventory: dict[str, Any],
    diagram_manifest: dict[str, Any],
    output_path: Path | None = None,
    *,
    verified_revision: bool = False,
) -> dict[str, Any]:
    """Assemble and save the complete 20-worksheet research workbook."""
    repo_root = repo_root.resolve()
    reports_dir = repo_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    xlsx_path = (output_path or (reports_dir / "Grover_vs_XY_Mixers_Complete_Research_Results.xlsx")).resolve()
    tbl_wrap = verified_revision
    tbl_max_w = 66 if verified_revision else 44

    # Load all repository result artifacts once.
    cp07 = _read_json(repo_root / "results/cp07_ideal_optimization.json")
    cp08 = _read_json(repo_root / "results/cp08_backend_noise_validation.json")
    cp09 = _read_json(repo_root / "results/cp09_noisy_qaoa.json")
    cp10_pf = _read_json(repo_root / "results/cp10_qpu_preflight_20261219T154053Z_layout_cp10_3.json")
    cp10_res = _read_json(repo_root / "results/cp10_qpu_hardware_results.json")
    cp10_rec = _read_json(repo_root / "results/cp10_submitted_job_receipt.json")
    cp11 = _read_json(repo_root / "results/cp11_matched_calibration_validation.json")
    cp11_1 = _read_json(repo_root / "results/cp11_1_statistical_audit.json")
    cp11_2 = _read_json(repo_root / "results/cp11_2_reporting_consistency_audit.json")
    cp12 = _read_json(repo_root / "results/cp12_noise_component_ablation.json")
    cp12_1 = _read_json(repo_root / "results/cp12_1_thermal_isolation_audit.json")
    cp12_2 = _read_json(repo_root / "results/cp12_2_statistical_consistency_audit.json")
    cp13_manifest = _read_json(repo_root / "data/multi_instance_cp13/manifest.json")
    cp13_audit = _read_json(repo_root / "results/cp13_multi_instance_audit.json")
    cp14 = _read_json(repo_root / "results/cp14_experimental_protocol.json")
    cp15_best = _read_json(repo_root / "results/cp15_plan_a_level_a/cp15_best_restarts.json")
    cp15_rest = _read_json(repo_root / "results/cp15_plan_a_level_a/cp15_primary_restarts.json")
    cp15_pol = _read_json(repo_root / "results/cp15_plan_a_level_a/cp15_selected_shared_policies.json")
    cp15_h6 = _read_json(repo_root / "results/cp15_plan_a_level_a/cp15_h6_candidate_scoring.json")
    cp15_led = _read_json(repo_root / "results/cp15_plan_a_level_a/cp15_resource_ledger.json")
    cp16a_pool = _read_json(repo_root / "results/cp16a_plan_a_level_b/cp16a_pooled_circuit_results.json")
    cp16a_sum = _read_json(repo_root / "results/cp16a_plan_a_level_b/cp16a_summary_by_split_encoding_depth.json")
    cp16a_led = _read_json(repo_root / "results/cp16a_plan_a_level_b/cp16a_resource_ledger.json")
    cp16b_h2 = _read_json(repo_root / "results/cp16b_plan_a_held_out_inference/cp16b_h2_primary_comparisons.json")
    cp16b_kw = _read_json(repo_root / "results/cp16b_plan_a_held_out_inference/cp16b_kendalls_w.json")
    cp16b_grp = _read_json(repo_root / "results/cp16b_plan_a_held_out_inference/cp16b_per_group_metrics.json")
    cp16b_sec = _read_json(repo_root / "results/cp16b_plan_a_held_out_inference/cp16b_secondary_comparisons.json")
    cp16b_tvh = _read_json(repo_root / "results/cp16b_plan_a_held_out_inference/cp16b_train_vs_held_out_summary.json")
    cp16b_1_claims = _read_json(repo_root / "results/cp16b_1_statistical_audit/cp16b_1_scientific_claim_audit.json")
    cp16b_1_sec = _read_json(repo_root / "results/cp16b_1_statistical_audit/cp16b_1_secondary_authorization_table.json")
    cp17_agg = _read_json(repo_root / "results/cp17_plan_b_level_a/cp17_aggregate_training_results.json")
    cp17_best = _read_json(repo_root / "results/cp17_plan_b_level_a/cp17_per_instance_best_results.json")
    cp17_rest = _read_json(repo_root / "results/cp17_plan_b_level_a/cp17_per_restart_results.json")
    cp17_pol = _read_json(repo_root / "results/cp17_plan_b_level_a/cp17_selected_shared_policies.json")
    cp17_h6 = _read_json(repo_root / "results/cp17_plan_b_level_a/cp17_h6_candidate_scoring.json")
    cp17_led = _read_json(repo_root / "results/cp17_plan_b_level_a/cp17_evaluation_count_ledger.json")
    cp17_res = _read_json(repo_root / "results/cp17_plan_b_level_a/cp17_resource_ledger.json")
    cp17_cent = _read_json(repo_root / "results/cp17_plan_b_level_a/cp17_h6_centroid_report.json")

    wb = openpyxl.Workbook()
    default_ws = wb.active
    wb.remove(default_ws)

    sheet_names = [
        "Read Me & Guide",
        "Executive Dashboard",
        "Checkpoint Index",
        "Classical Reference",
        "Dataset & Multi-Instance",
        "Encoding & Circuit Resources",
        "Ideal QAOA Results",
        "Calibration & Aer Noise",
        "IBM QPU Results",
        "Statistical Results & Audits",
        "Plan A Results",
        "Plan B Results",
        "Per-Instance Results",
        "Per-Restart Optimization",
        "H6 Candidate Scores",
        "Selected Shared Policies",
        "Resource Ledger",
        "Limitations & Claims",
        "Circuit Diagram Gallery",
        "Circuit Catalog",
    ]
    sheets = {name: wb.create_sheet(title=name) for name in sheet_names}

    # =========================================================================
    # 1. Read Me & Guide
    # =========================================================================
    ws = sheets["Read Me & Guide"]
    r = _style_banner(
        ws,
        "Grover vs. XY Mixers for Recurrent Model Identification — Master Research Workbook (CP-00 to CP-17)",
        f"Generated UTC: {datetime.now(timezone.utc).isoformat()} | Source Git HEAD: {provenance_report['head_at_verification']} | Offline Consolidated Evidence",
        max_col=6,
    )
    r = _write_section_heading(ws, r, "1. Methodological & Scientific Guardrails Incorporated", span_cols=6, warn=True)
    guard_rows = [
        ["Guardrail / Audit", "Resolution Applied Across This Workbook", "Source Checkpoint"],
        ["CP-11.2 CI vs p-value Duality", "Newcombe-Wilson 95% CI vs Wald/score p-values reported with exact method labels; binary_grover_p0 ΔP(Feas)=+0.0073 is not treated as significant.", "CP-11.2"],
        ["CP-12.1 Thermal Isolation", "thermal_relaxation=False reallocated gate infidelity in CP-12; only CP-12.1 depolarizing-held variants represent valid thermal isolation.", "CP-12.1"],
        ["CP-12.2 Estimand Parity", "Pooled shot differences and Newcombe intervals separated cleanly from 5-repetition paired t-intervals.", "CP-12.2"],
        ["CP-13.1 Recovery Scope", "Held-out split has 30/30 (100%) classical recovery only because failure groups D->E and E->D fell into training (39/45=86.7%); training presence does not imply quantum recovery.", "CP-13.1"],
        ["CP-14.2/14.3 Statistical & H6 Rules", "Objective P_feas * E[C|F] zero-for-invalid vs E[C|F] conditional explicitly separated; group cluster n=5 DF=4 is primary H2 unit.", "CP-14.2 / CP-14.3"],
        ["CP-16B.1 Exploratory Reclassification", "All 42 secondary vs-p=0 p-values are explicitly tagged Exploratory / Descriptive; only the 6 primary H2 group comparisons carry Holm correction.", "CP-16B.1"],
        ["Binary Mixer Naming", "Described consistently as a rank-one Grover-style projector mixer U P_0(-beta) U^dagger, never Grover amplitude amplification search.", "CP-05 / CP-07"],
        ["Routed vs Unrouted Counts", "Unrouted [u, cx] estimates are explicitly flagged separate from heavy-hex ibm_fez routed CZ counts (~2-3x higher).", "CP-05.1 / CP-10.3"],
        ["CP-17 Budget-Bounded Optimization", "CP-17 records 175 max-evaluation hits (out of 2,160 restarts, 4,000-eval cap) explicitly as budget-bounded best restarts.", "CP-17"],
        ["CP-17 Centroid & Plan B Scope", "Two-stage [0,2pi]^{2p} Euclidean centroid carries periodic wrap-around limitation; Plan B results cover ideal training ONLY (Aer/held-out/QPU deferred).", "CP-17"],
        ["Excel Precision & Formula Policy", "Full 17-digit decimals are preserved in canonical text fields alongside float cells; summary formulas (=SUM/=AVERAGE) use openpyxl without cached Excel COM evaluation.", "CP-17.2"],
    ]
    r = _write_table(ws, r, guard_rows[0], guard_rows[1:], table_name="TblReadMeGuardrails", freeze_pane="A5", max_col_width=tbl_max_w, wrap_long_text=tbl_wrap)

    r = _write_section_heading(ws, r, "2. Worksheet Navigation Index (All 20 Tabs)", span_cols=6)
    nav_descriptions = {
        "Read Me & Guide": "Overview, conventions, statistical rules, and quick links.",
        "Executive Dashboard": "KPI summary across CP-01..CP-17 plus native Excel comparison charts.",
        "Checkpoint Index": "Chronological git commits (cf21ccd..fa1448d) & deliverable map.",
        "Classical Reference": "Duffing ODE parameters, candidate A..E library, D_raw, 25 ranked sequences.",
        "Dataset & Multi-Instance": "CP-13 75 instances, SHA-256 digests, and CP-13.1 recovery clarification.",
        "Encoding & Circuit Resources": "Unrouted logical vs routed IBM ibm_fez CP-10.3 physical gate counts.",
        "Ideal QAOA Results": "CP-06/CP-07 ideal statevector B->D benchmarks (p=0,1,2).",
        "Calibration & Aer Noise": "CP-08/10.3 calibration snapshots, diagnostics, CP-09 & CP-12/12.1 noise ablations.",
        "IBM QPU Results": "Physical IBM ibm_fez job dcjahae3bgfs73doqkgg vs Matched Aer + TVD chart.",
        "Statistical Results & Audits": "CP-11.2, CP-12.2, CP-14 H1-H6, CP-16B primary Holm, Kendall W, CP-16B.1 claim audit.",
        "Plan A Results": "CP-15 training, CP-16A Aer strata (18), CP-16B held-out group summaries (15).",
        "Plan B Results": "CP-17 aggregate training summaries (9), budget ledger, centroids, zero held-out audit.",
        "Per-Instance Results": "540 rows: all 270 CP-16A Plan A circuits + all 270 CP-17 Plan B training bests.",
        "Per-Restart Optimization": "All 2,520 individual COBYLA restarts (360 CP-15 + 2,160 CP-17).",
        "H6 Candidate Scores": "All 13,860 individual H6 candidate-instance scores (1,440 CP-15 + 12,420 CP-17).",
        "Selected Shared Policies": "All 12 frozen shared policies (6 Plan A + 6 Plan B) + anchor angles.",
        "Resource Ledger": "Unified COBYLA, H6, Aer, QPU, wall-clock & guardrail ledger.",
        "Limitations & Claims": "Structured inventory of threats to validity and scientific claims.",
        "Circuit Diagram Gallery": "Embedded PNG circuit thumbnails + hyperlinks to SVG/PNG/PDF.",
        "Circuit Catalog": "Complete circuit gate catalog (logical + CP-10.3 QPY) and repository SHA-256 summary.",
    }
    nav_rows = []
    for idx, sname in enumerate(sheet_names, start=1):
        nav_rows.append([idx, sname, nav_descriptions[sname]])
    nav_start = r
    r = _write_table(ws, r, ["#", "Worksheet", "Description & Contents"], nav_rows, table_name="TblWorkbookNav")
    for idx, sname in enumerate(sheet_names):
        cell = ws.cell(row=nav_start + 1 + idx, column=2)
        cell.hyperlink = f"#'{sname}'!A1"
        cell.font = FONT_LINK

    # =========================================================================
    # 2. Executive Dashboard
    # =========================================================================
    ws = sheets["Executive Dashboard"]
    r = _style_banner(
        ws,
        "Executive Research Dashboard — Ideal, Aer Noise, Physical QPU & Multi-Instance Scaling",
        "All metrics reproduced verbatim from committed artifacts; charts point directly to workbook ranges.",
        max_col=10,
    )
    r = _write_section_heading(ws, r, "1. Canonical B->D Reference Benchmark at Depth p=2 (Ideal vs Matched Aer vs IBM QPU ibm_fez)", span_cols=10)
    cp11_by_id = {c["circuit_id"]: c for c in cp11["circuits"]}
    exec_p2_headers = [
        "Encoding", "Depth", "Transpiled Depth (QPY)", "QPY CZ Count",
        "Ideal P(Feas)", "Matched Aer P(Feas)", "IBM QPU P(Feas)",
        "Ideal P(Opt)", "Matched Aer P(Opt)", "IBM QPU P(Opt)",
    ]
    exec_p2_rows = []
    for cid in ("one_hot_p2", "domain_wall_p2", "binary_grover_p2"):
        c = cp11_by_id[cid]
        exec_p2_rows.append([
            c["encoding_name"], c["depth_p"],
            c["compiled_resources"]["transpiled_depth"],
            c["compiled_resources"]["cz_count"],
            c["ideal_reference"]["feasible_probability"],
            c["matched_aer"]["pooled_metrics"]["feasible_probability"],
            c["physical_qpu"]["metrics"]["feasible_probability"],
            c["ideal_reference"]["optimal_probability"],
            c["matched_aer"]["pooled_metrics"]["optimal_probability"],
            c["physical_qpu"]["metrics"]["optimal_probability"],
        ])
    tbl1_start = r
    r = _write_table(ws, r, exec_p2_headers, exec_p2_rows, table_name="TblExecP2QPU", freeze_pane="A5")

    r = _write_section_heading(ws, r, "2. Plan A Held-Out (Aer) vs. Plan B Ideal Training (Train ONLY — Plan B Aer/Held-Out Deferred)", span_cols=10)
    cp16a_strata = {(s["split"], s["encoding_name"], s["depth_p"]): s for s in cp16a_sum["strata_by_split_encoding_depth"]}
    cp17_agg_map = {(s["encoding_name"], s["depth_p"]): s for s in cp17_agg["summaries"]}
    exec_plan_headers = [
        "Encoding", "Depth p",
        "Plan A Held-Out P(Feas) [Aer]", "Plan A Held-Out P(Opt) [Aer]", "Plan A Held-Out Norm Cond Gap [Aer]", "Plan A Held-Out Uncond Obj [Aer]",
        "Plan B Train-Only P(Opt) [Ideal]", "Plan B Train-Only Norm Cost [Ideal]", "CP-17 H6 Policy J_train [Ideal]", "Source Artifact",
    ]
    cp17_pol_map = {(p["encoding_name"], p["depth_p"]): p for p in cp17_pol["selected_policies"]}
    exec_plan_rows = []
    for enc in ("one_hot", "domain_wall", "binary_grover"):
        for dp in (1, 2):
            s_ho = cp16a_strata[("test", enc, dp)]
            s_pb = cp17_agg_map[(enc, dp)]
            p_pb = cp17_pol_map[(enc, dp)]
            exec_plan_rows.append([
                enc, dp,
                s_ho["pooled_feasible_probability"]["mean"],
                s_ho["pooled_optimal_probability"]["mean"],
                s_ho["pooled_normalized_conditional_optimality_gap"]["mean"],
                s_ho["pooled_unconditional_feasible_sum_objective"]["mean"],
                s_pb["individual_optima"]["group_weighted_opt_prob"],
                s_pb["individual_optima"]["group_weighted_normalized_cost"],
                p_pb["group_weighted_j_train"],
                "cp16a_summary_by_split_encoding_depth.json; cp17_aggregate_training_results.json",
            ])
    tbl2_start = r
    r = _write_table(ws, r, exec_plan_headers, exec_plan_rows, table_name="TblExecPlanComparison")

    # Add two real OpenPyXL BarCharts below the tables on Executive Dashboard.
    chart1 = BarChart()
    chart1.type = "col"
    chart1.style = 10
    chart1.title = "p=2 Feasibility: Ideal vs Matched Aer vs IBM QPU (ibm_fez)"
    chart1.y_axis.title = "Feasible Probability"
    data1 = Reference(ws, min_col=5, min_row=tbl1_start, max_col=7, max_row=tbl1_start + len(exec_p2_rows))
    cats1 = Reference(ws, min_col=1, min_row=tbl1_start + 1, max_row=tbl1_start + len(exec_p2_rows))
    chart1.add_data(data1, titles_from_data=True)
    chart1.set_categories(cats1)
    chart1.width = 15
    chart1.height = 8.5
    ws.add_chart(chart1, f"A{r}")

    chart2 = BarChart()
    chart2.type = "col"
    chart2.style = 11
    chart2.title = "Plan A Held-Out Feasibility & Opt Prob (Aer) vs Plan B Ideal Opt Prob"
    chart2.y_axis.title = "Probability"
    data2 = Reference(ws, min_col=3, min_row=tbl2_start, max_col=4, max_row=tbl2_start + len(exec_plan_rows))
    cats2 = Reference(ws, min_col=1, min_row=tbl2_start + 1, max_row=tbl2_start + len(exec_plan_rows))
    chart2.add_data(data2, titles_from_data=True)
    chart2.set_categories(cats2)
    chart2.width = 16
    chart2.height = 8.5
    ws.add_chart(chart2, f"F{r}")

    # =========================================================================
    # 3. Checkpoint Index
    # =========================================================================
    ws = sheets["Checkpoint Index"]
    r = _style_banner(ws, "Chronological Research Checkpoint Index (CP-00 through CP-17.1)", "Verified via git ancestry on branch main.", max_col=6)
    cp_rows = []
    for entry in provenance_report["checkpoint_commits"]:
        cp_rows.append([
            entry["checkpoint"],
            entry["resolved_commit"] or entry["expected_commit"],
            entry["subject"],
            "Verified Ancestor" if entry["is_ancestor_of_head"] else "Missing",
            f"{provenance_report['repository_root']}",
        ])
    cp_rows.append([
        "CP-17.1",
        "WORKING_DELIVERABLE",
        "docs: add comprehensive research workbook and circuit diagram atlas",
        "Current Build",
        "reports/",
    ])
    _write_table(ws, r, ["Checkpoint", "Git Commit Hash", "Commit Subject", "Ancestry Status", "Primary Scope"], cp_rows, table_name="TblCheckpointIndex", freeze_pane="A5")

    # =========================================================================
    # 4. Classical Reference
    # =========================================================================
    ws = sheets["Classical Reference"]
    r = _style_banner(ws, "CP-01 / CP-02 Classical Switching Duffing Reference & Exhaustive Truth", "Canonical B->D problem (seed=42, gamma_s=0.05) solved identically by Exhaustive Enumeration and Dynamic Programming.", max_col=8)
    r = _write_section_heading(ws, r, "1. Five Candidate Governing Duffing Models (A through E)", span_cols=8)
    lib = default_candidate_library()
    cand_rows = [[m.label, m.alpha, m.beta, m.identifier, m.description, "src/qaoa_model_selection/dynamics/candidate_models.py"] for m in lib.models]
    r = _write_table(ws, r, ["Label", "Linear alpha", "Cubic beta", "Identifier", "Physical Description", "Source"], cand_rows, table_name="TblCandidateModels", freeze_pane="A5")

    r = _write_section_heading(ws, r, "2. Canonical B->D Reconstruction Cost Matrix D_raw & Row-Max Normalized D_norm", span_cols=8)
    raw_cost = np.asarray(cp07["problem"]["raw_cost_matrix"], dtype=np.float64)
    labels = tuple(cp07["problem"]["candidate_labels"])
    dmat_rows = []
    for w_idx, true_lbl in enumerate(cp07["problem"]["true_regimes"]):
        row_raw = raw_cost[w_idx]
        rmax = float(np.max(row_raw))
        dmat_rows.append([f"Window {w_idx} (true={true_lbl}) RAW"] + [float(x) for x in row_raw] + ["results/cp07_ideal_optimization.json"])
        dmat_rows.append([f"Window {w_idx} (true={true_lbl}) NORM"] + [float(x / rmax) for x in row_raw] + ["Computed from D_raw / row_max"])
    r = _write_table(ws, r, ["Window / Scale"] + [f"Model {l}" for l in labels] + ["Source"], dmat_rows, table_name="TblCanonicalCostMatrix")

    r = _write_section_heading(ws, r, "3. Exact Ranked 25-Assignment Classical Landscape (CP-02 Exhaustive = Dynamic Programming)", span_cols=8)
    ex_res = solve_exhaustive(raw_cost, switching_penalty=0.05, candidate_labels=labels)
    dp_res = solve_dynamic_programming(raw_cost, switching_penalty=0.05, candidate_labels=labels)
    rank_rows = []
    for rank, rec in enumerate(ex_res.sorted_assignments, start=1):
        seq_str = "|".join(rec.labels)
        switched = rec.labels[0] != rec.labels[1]
        rank_rows.append([
            rank,
            seq_str,
            bool(switched),
            float(rec.total_cost),
            float(rec.total_cost - ex_res.min_cost),
            "DP == Exhaustive" if dp_res.best_labels == ex_res.best_labels else "MISMATCH",
            "solve_exhaustive / cp02_classical_reference",
        ])
    _write_table(ws, r, ["Rank", "Assignment", "Switch Penalty Applied?", "Exact Cost C(s)", "Gap vs C*", "DP Agreement", "Source"], rank_rows, table_name="TblClassical25Ranked")

    # =========================================================================
    # 5. Dataset & Multi-Instance
    # =========================================================================
    ws = sheets["Dataset & Multi-Instance"]
    r = _style_banner(ws, "CP-13 Multi-Instance Benchmark & CP-13.1 Clarified Recovery Audit", "75 instances (25 true sequence pairs x 3 noise realizations), split 15 train / 10 held-out groups; Plan A uses 5 train + 5 held-out groups.", max_col=12)
    r = _write_section_heading(ws, r, "1. CP-13.1 Recovery Summary & Limitation (75 Instances)", span_cols=12, warn=True)
    rec_stat = cp13_audit["recovery_statistics"]
    rec_rows = [
        ["Overall (75 instances)", rec_stat["overall"]["total"], rec_stat["overall"]["recovered"], rec_stat["overall"]["rate"], "Exact 2-window recovery across all 25 groups x 3 realizations", "cp13_multi_instance_audit.json"],
        ["Training Split (45 instances)", rec_stat["train"]["total"], rec_stat["train"]["recovered"], rec_stat["train"]["rate"], "Contains all 6 failures: D->E (3/3 failed) and E->D (3/3 failed)", "cp13_multi_instance_audit.json"],
        ["Held-Out Split (30 instances)", rec_stat["test_held_out"]["total"], rec_stat["test_held_out"]["recovered"], rec_stat["test_held_out"]["rate"], "100% due to split luck (no D->E or E->D in held-out), NOT absence of model ambiguity", "cp13_multi_instance_audit.json"],
    ]
    r = _write_table(ws, r, ["Partition", "Instances", "Recovered", "Recovery Rate", "CP-13.1 Clarified Limitation Note", "Source Artifact"], rec_rows, table_name="TblCP13RecoverySummary", freeze_pane="A5")

    r = _write_section_heading(ws, r, "2. Complete 75-Instance CP-13 Dataset Manifest", span_cols=12)
    plan_a_train = set(cp14["execution_plans"]["plan_a_conservative"]["group_selection"]["train_groups_subset"])
    plan_a_test = set(cp14["execution_plans"]["plan_a_conservative"]["group_selection"]["test_groups_subset"])
    ds_headers = [
        "Instance ID", "Seq Grp", "Realization", "Seed", "Split", "Plan A Subset",
        "Opt Labels", "Optimal Cost", "Runner-Up Labels", "Runner-Up Cost",
        "Optimality Gap", "True Seq Recovered", "Source Artifact",
    ]
    ds_rows = []
    for inst in cp13_manifest["instances"]:
        sg = inst["true_sequence_key"]
        pa_tag = "Plan A Train" if sg in plan_a_train else ("Plan A Held-Out" if sg in plan_a_test else "Plan B Only")
        ds_rows.append([
            inst["instance_id"], sg, inst["realization_index"], inst["seed"], inst["split"], pa_tag,
            "|".join(inst["dp_optimal_labels"]), inst["optimal_cost"],
            "|".join(inst["runner_up_labels"]), inst["runner_up_cost"],
            inst["optimality_gap"], inst["true_sequence_recovered"],
            "data/multi_instance_cp13/manifest.json",
        ])
    _write_table(ws, r, ds_headers, ds_rows, table_name="TblCP13Instances75")

    # =========================================================================
    # 6. Encoding & Circuit Resources
    # =========================================================================
    ws = sheets["Encoding & Circuit Resources"]
    r = _style_banner(ws, "Encoding Subspaces & Logical vs. Routed IBM Hardware Circuit Resources", "Explicitly distinguishes unrouted logical resource metrics (CP-03..CP-06) from heavy-hex routed ibm_fez QPY metrics (CP-10.3).", max_col=12)
    res_headers = [
        "Encoding", "Depth p", "Logical Qubits", "Valid Per Win", "Joint Valid / Full Hilbert",
        "Logical Depth (QAOA)", "Logical 2Q Gates",
        "Routed ibm_fez QPY Depth", "Routed QPY 1Q (sx+rz+x)", "Routed QPY CZ",
        "Routed QPY SWAP", "Est Duration (us)", "Physical Layout", "Source",
    ]
    cp11_by_enc_p = {(c["encoding_name"], int(c["depth_p"])): c for c in cp11["circuits"]}
    enc_objs = {"one_hot": OneHotEncoding(), "domain_wall": DomainWallEncoding(), "binary_grover": BinaryGroverEncoding()}
    cp17_p_map = {(p["encoding_name"], int(p["depth_p"])): p for p in cp17_pol["selected_policies"]}
    res_rows = []
    for ek, eo in enc_objs.items():
        vq = eo.num_models
        jq = vq * vq
        tot_h = 2 ** (eo.qubits_per_window * 2)
        for dp in (0, 1, 2):
            gammas = () if dp == 0 else tuple(float(g) for g in cp17_p_map[(ek, dp)]["example_bd_anchor_circuit_gammas"])
            betas = () if dp == 0 else tuple(float(b) for b in cp17_p_map[(ek, dp)]["example_bd_anchor_circuit_betas"])
            lqc = build_qaoa_circuit(eo, raw_cost, 0.05, gammas, betas).circuit
            two_q = sum(1 for inst in lqc.data if inst.operation.num_qubits >= 2 and inst.operation.name != "barrier")
            hw = cp11_by_enc_p[(ek, dp)]
            hr = hw["compiled_resources"]
            res_rows.append([
                ek, dp, lqc.num_qubits, vq, f"{jq} / {tot_h} ({100.0 * jq / tot_h:.2f}%)",
                int(lqc.depth()), int(two_q),
                hr["transpiled_depth"], hr["one_qubit_gate_count"], hr["cz_count"],
                hr["swap_count"], round(hr["estimated_duration_seconds"] * 1e6, 3),
                hw["physical_layout"], "cp10_compiled_circuits_20261219T154053Z_layout_cp10_3.qpy",
            ])
    _write_table(ws, r, res_headers, res_rows, table_name="TblEncodingResources", freeze_pane="A5")

    # =========================================================================
    # 7. Ideal QAOA Results
    # =========================================================================
    ws = sheets["Ideal QAOA Results"]
    r = _style_banner(ws, "CP-07 Ideal Statevector Variational Optimization Results (Canonical B->D)", "Fair normalized [0, 2*pi] COBYLA optimization across all 3 encodings at p=0, 1, 2.", max_col=12)
    id_headers = [
        "Encoding", "Depth p", "Best Restart", "Best Expected Cost <C>", "Best Norm Cost",
        "Best P(Opt)", "Median <C>", "Worst <C>", "Best Gap (<C>-C*)",
        "Mean Evals", "Success / Eval-Limit", "Source",
    ]
    id_rows = []
    for p0 in cp07["p0_baseline"]:
        id_rows.append([
            p0["encoding_name"], 0, None, p0["expected_cost"], p0["normalized_cost"],
            p0["optimal_probability"], p0["expected_cost"], p0["expected_cost"], p0["optimality_gap"],
            1.0, "parameter-free p=0", "results/cp07_ideal_optimization.json",
        ])
    for opt in cp07["optimization_summaries"]:
        id_rows.append([
            opt["encoding_name"], opt["depth_p"], opt["best_restart_index"],
            opt["best_expected_cost"], opt["best_normalized_cost"],
            opt["best_optimal_probability"], opt["median_expected_cost"], opt["worst_expected_cost"],
            opt["best_optimality_gap"], opt["mean_evaluations"],
            f"{opt['successful_terminations']} / {opt['eval_limit_hits']} (of {opt['num_restarts']})",
            "results/cp07_ideal_optimization.json",
        ])
    _write_table(ws, r, id_headers, id_rows, table_name="TblCP07Ideal", freeze_pane="A5")

    # =========================================================================
    # 8. Calibration & Aer Noise
    # =========================================================================
    ws = sheets["Calibration & Aer Noise"]
    r = _style_banner(ws, "IBM Calibration Snapshots, CP-08 Diagnostics, CP-09 Benchmark & CP-12/12.1 Ablations", "Includes exact distinction between legacy CP-08/09 layout [0..22] and audited CP-10.3 layout [140..122], plus CP-12.1 thermal isolation fix.", max_col=12)
    if verified_revision:
        r = _write_section_heading(ws, r, "0. IBM Quantum ibm_fez Frozen Calibration Snapshot Comparison (CP-08/09 Dec 18 vs CP-10.3/16A Dec 19)", span_cols=12)
        fcal09 = cp09["frozen_calibration"]
        cal10 = cp10_pf["calibration_snapshot"]
        meds = cal10["comparison_vs_cp08"]["device_wide_medians"]
        snap_rows = [
            [
                "CP-08 / CP-09 (Historical)", "ibm_fez v1.3.37 (156Q)",
                fcal09["calibration_last_update_utc"], fcal09["retrieval_timestamp_utc"],
                "[0, 1, 2, 3, 4, 16, 5, 23, 6, 22]",
                meds["cp08_t1_seconds"] * 1e6, meds["cp08_t2_seconds"] * 1e6,
                meds["cp08_readout_error"], meds["cp08_cz_error"],
                fcal09["snapshot_sha256"], fcal09["reconstructed_noise_model_sha256"],
                fcal09["snapshot_file"],
            ],
            [
                "CP-10.3 / CP-11 / CP-12 / CP-16A (Authoritative)", "ibm_fez v1.3.37 (156Q)",
                cal10["calibration_last_update_utc"], cal10["retrieval_timestamp_utc"],
                "[140, 141, 142, 143, 144, 145, 136, 123, 124, 122]",
                meds["cp10_t1_seconds"] * 1e6, meds["cp10_t2_seconds"] * 1e6,
                meds["cp10_readout_error"], meds["cp10_cz_error"],
                cal10["snapshot_sha256"], cal10["cp10_local_aer_noise_model_sha256"],
                cal10["snapshot_file"],
            ],
        ]
        r = _write_table(
            ws, r,
            ["Snapshot Role", "Backend", "Cal Last Update UTC", "Retrieval UTC", "Physical Layout (10Q Prefix)", "Median T1 (us)", "Median T2 (us)", "Median RO Error", "Median CZ Error", "Canonical Snapshot SHA-256", "Aer Noise-Model SHA-256", "Snapshot File"],
            snap_rows, table_name="TblCalibrationSnapshots", freeze_pane="A5", max_col_width=tbl_max_w, wrap_long_text=tbl_wrap,
        )
    r = _write_section_heading(ws, r, "1. CP-08 Diagnostic Circuits (q140, q141; 4,096 Shots)", span_cols=12)
    diag_rows = []
    for d in cp08["diagnostics"]:
        diag_rows.append([
            d["name"], d["physical_qubits"], d["transpiled_depth"], d["transpiled_gate_counts"],
            d["shots"], d["metrics"]["tvd_noisy_vs_exact_theory"], d["metrics"]["tvd_noisy_vs_ideal_sim"],
            "results/cp08_backend_noise_validation.json",
        ])
    r = _write_table(ws, r, ["Diagnostic Circuit", "Physical Qubits", "Transpiled Depth", "Gate Counts", "Shots", "TVD vs Exact", "TVD vs Ideal Sim", "Source"], diag_rows, table_name="TblCP08Diag", freeze_pane="A5")

    r = _write_section_heading(ws, r, "2. CP-09 Frozen Calibration Noisy Aer Benchmark (2026-12-18 Snapshot, Legacy Layout [0..22])", span_cols=12)
    cp09_rows = []
    for b in cp09["benchmarks"]:
        tr = b["transpiled_resources"]
        agg = b["noisy_finite_shot"]["aggregates"]
        cp09_rows.append([
            b["encoding_name"], b["depth_p"], tr["physical_qubits"], tr["transpiled_depth"], tr["cz_count"],
            b["exact_ideal_statevector"]["optimal_probability"],
            agg["feasible_probability"]["mean"],
            agg["optimal_probability"]["mean"],
            agg["conditional_expected_cost"]["mean"],
            agg["tvd_full_vs_ideal_statevector"]["mean"],
            "results/cp09_noisy_qaoa.json",
        ])
    r = _write_table(ws, r, ["Encoding", "p", "Layout", "Depth", "CZ", "Ideal P(Opt)", "Aer P(Feas)", "Aer P(Opt)", "Aer E[C|F]", "Aer Full TVD", "Source"], cp09_rows, table_name="TblCP09Aer")

    r = _write_section_heading(ws, r, "3. CP-12 / CP-12.1 Noise-Component Ablation Study (CP-12.1 Isolates Thermal Relaxation Correctly)", span_cols=12, warn=True)
    ab_rows = []
    # Report all 8 non-baseline variants x 9 circuits (72 rows) marking CP-12.1 vs unaffected CP-12.
    cp12_1_deltas = cp12_1["corrected_ablation_deltas_vs_baseline"]
    cp12_1_reruns = cp12_1["rerun_variants"]
    cp12_base = cp12["variants"]["baseline"]["circuits"]
    for cid in cp12_1_deltas:
        base_f = cp12_base[cid]["pooled_metrics"]["feasible_probability"]
        base_o = cp12_base[cid]["pooled_metrics"]["optimal_probability"]
        for vname, dv in cp12_1_deltas[cid].items():
            if vname in cp12_1_reruns:
                v_pm = cp12_1_reruns[vname]["circuits"][cid]["pooled_metrics"]
                src_tag = "CP-12.1 (thermal isolated)"
            else:
                v_pm = cp12["variants"][vname]["circuits"][cid]["pooled_metrics"]
                src_tag = "CP-12 (verified unaffected in CP-12.1)"
            ab_rows.append([
                cid, vname, base_f, base_o,
                v_pm["feasible_probability"],
                dv["delta_feasible_probability"]["delta"],
                v_pm["optimal_probability"],
                dv["delta_optimal_probability"]["delta"],
                v_pm.get("tvd_full_vs_ideal", v_pm.get("tvd_vs_ideal")),
                src_tag,
            ])
    _write_table(ws, r, ["Circuit ID", "Ablation Variant", "Baseline P(Feas)", "Baseline P(Opt)", "Variant P(Feas)", "Delta P(Feas)", "Variant P(Opt)", "Delta P(Opt)", "Variant TVD Full", "Provenance"], ab_rows, table_name="TblCP12Ablations")

    # =========================================================================
    # 9. IBM QPU Results
    # =========================================================================
    ws = sheets["IBM QPU Results"]
    r = _style_banner(
        ws,
        f"CP-10 Physical IBM QPU (ibm_fez Job {cp10_rec['job_id']}) vs. CP-11 Matched-Calibration Aer",
        f"Layout [140,141,142,143,144,145,136,123,124,122] | 9 PUBs x 2,048 = 18,432 physical QPU shots vs 5x2,048=10,240 Aer shots per circuit.",
        max_col=14,
    )
    cp11_1_by_id = {c["circuit_id"]: c for c in cp11_1["circuits"]}
    cp11_2_by_id = {c["circuit_id"]: c for c in cp11_2["circuits"]}
    qpu_headers = [
        "Circuit ID", "Encoding", "p", "QPY Depth", "QPY CZ",
        "Ideal P(Opt)", "Matched Aer P(Feas)", "Physical QPU P(Feas)", "QPU-Aer ΔP(Feas)",
        "Matched Aer P(Opt)", "Physical QPU P(Opt)", "QPU E[C|F]",
        "Full TVD (QPU vs Aer) Method A", "Cond Feas TVD (QPU vs Aer)",
        "Source",
    ]
    qpu_rows = []
    for c in cp11["circuits"]:
        cid = c["circuit_id"]
        a1 = cp11_1_by_id[cid]
        qpu_rows.append([
            cid, c["encoding_name"], c["depth_p"],
            c["compiled_resources"]["transpiled_depth"], c["compiled_resources"]["cz_count"],
            c["ideal_reference"]["optimal_probability"],
            c["matched_aer"]["pooled_metrics"]["feasible_probability"],
            c["physical_qpu"]["metrics"]["feasible_probability"],
            c["physical_qpu"]["metrics"]["feasible_probability"] - c["matched_aer"]["pooled_metrics"]["feasible_probability"],
            c["matched_aer"]["pooled_metrics"]["optimal_probability"],
            c["physical_qpu"]["metrics"]["optimal_probability"],
            c["physical_qpu"]["metrics"]["conditional_expected_cost"],
            a1["tvd_method_a_pooled"]["aer_vs_qpu_full_bootstrap"]["point_estimate"],
            a1["tvd_method_a_pooled"]["tvd_conditional_feasible"]["aer_vs_qpu"],
            "cp10_qpu_hardware_results.json; cp11_1_statistical_audit.json",
        ])
    qtbl_start = r
    r = _write_table(ws, r, qpu_headers, qpu_rows, table_name="TblIBM_QPU_CP10_11", freeze_pane="A5", max_col_width=tbl_max_w, wrap_long_text=tbl_wrap)
    if verified_revision:
        sum_row = r - 1
        ws.cell(row=sum_row, column=1, value="Summary Formulas (Mean across 9 Circuits)").font = FONT_BOLD
        ws.cell(row=sum_row, column=7, value=f"=AVERAGE(G{qtbl_start + 1}:G{qtbl_start + len(qpu_rows)})").number_format = "0.000000"
        ws.cell(row=sum_row, column=8, value=f"=AVERAGE(H{qtbl_start + 1}:H{qtbl_start + len(qpu_rows)})").number_format = "0.000000"
        ws.cell(row=sum_row, column=9, value=f"=AVERAGE(I{qtbl_start + 1}:I{qtbl_start + len(qpu_rows)})").number_format = "0.000000"
        r = sum_row + 2

    qchart = BarChart()
    qchart.type = "col"
    qchart.title = "Matched Aer vs. Physical IBM ibm_fez QPU Feasible Probability (9 Circuits)"
    qchart.y_axis.title = "Feasible Probability"
    qdata = Reference(ws, min_col=7, min_row=qtbl_start, max_col=8, max_row=qtbl_start + len(qpu_rows))
    qcats = Reference(ws, min_col=1, min_row=qtbl_start + 1, max_row=qtbl_start + len(qpu_rows))
    qchart.add_data(qdata, titles_from_data=True)
    qchart.set_categories(qcats)
    qchart.width = 18
    qchart.height = 9
    ws.add_chart(qchart, f"A{r}")

    # =========================================================================
    # 10. Statistical Results & Audits
    # =========================================================================
    ws = sheets["Statistical Results & Audits"]
    r = _style_banner(ws, "Statistical Inference, Multiple-Testing Correction & Claim Audits (CP-11.2, CP-14, CP-16B, CP-16B.1)", "Primary confirmatory family = 6 group-level H2 comparisons (n=5 groups, df=4, Holm corrected). All 42 secondary vs-p=0 tests are Exploratory/Descriptive.", max_col=12)
    r = _write_section_heading(ws, r, "1. CP-16B Primary Confirmatory H2 Group-Clustered Comparisons (Holm Family Size = 6)", span_cols=12)
    h2_headers = [
        "Comparison ID", "Depth p", "Pair", "Mean A", "Mean B", "Mean Diff (A-B)",
        "t-stat", "Raw p-value", "Holm Adjusted p (m=6)", "95% Student-t CI",
        "95% Cluster Bootstrap CI", "Wins/Ties/Losses", "Significant at Holm 0.05?",
    ]
    h2_rows = []
    for cmp_item in cp16b_h2["comparisons"]:
        h2_rows.append([
            cmp_item["comparison_id"], cmp_item["depth_p"], cmp_item["pair_key"],
            cmp_item["mean_a"], cmp_item["mean_b"], cmp_item["mean_paired_group_diff"],
            cmp_item["t_statistic"], cmp_item["unadjusted_p_value"], cmp_item["holm_adjusted_p_6_family"],
            cmp_item["ci95_paired_student_t"], cmp_item["ci95_group_cluster_bootstrap"],
            f"{cmp_item['strict_wins']}/{cmp_item['ties']}/{cmp_item['strict_losses']}",
            cmp_item["holm_significant_at_0_05"],
        ])
    r = _write_table(ws, r, h2_headers, h2_rows, table_name="TblCP16BPrimaryH2", freeze_pane="A5")

    r = _write_section_heading(ws, r, "2. CP-16B.1 Scientific Claim Audit & Secondary Exploratory Tests (42 Tests)", span_cols=12, warn=True)
    claim_rows = [
        [c["claim_id"], c["topic"], c["classification"], c["verdict"], c["statement"], "cp16b_1_scientific_claim_audit.json"]
        for c in cp16b_1_claims["claims"]
    ]
    r = _write_table(ws, r, ["Claim ID", "Topic", "Audit Classification", "Verdict", "Verified Statement", "Source"], claim_rows, table_name="TblCP16B1Claims")

    sec_auth_rows = [
        [
            idx,
            f"{e.get('encoding_name')} | {e.get('metric')}",
            e.get("comparison"),
            e.get("audit_classification"),
            e.get("authorization_status"),
            f"confirmatory_allowed={e.get('confirmatory_claim_permitted')} ({e.get('description', '')})",
            "cp16b_1_secondary_authorization_table.json",
        ]
        for idx, e in enumerate(cp16b_1_sec["entries"], start=1)
    ]
    _write_table(ws, r, ["Test #", "Encoding & Metric", "Comparison", "Audit Classification", "Authorization Status", "Allowed Interpretation", "Source"], sec_auth_rows, table_name="TblCP16B1Secondary42")

    # =========================================================================
    # 11. Plan A Results
    # =========================================================================
    ws = sheets["Plan A Results"]
    r = _style_banner(ws, "Plan A End-to-End Summary (CP-15 Level A Train -> CP-16A Aer -> CP-16B Held-Out)", "5 training sequence groups + 5 held-out sequence groups (3 realizations/group = 30 instances; 270 circuit evaluations).", max_col=12)
    r = _write_section_heading(ws, r, "1. CP-16A 18 Split x Encoding x Depth Strata Summary (Pooled Shots)", span_cols=12)
    pa_headers = [
        "Split", "Encoding", "p", "Circuits", "Groups", "Total Shots",
        "Mean Depth", "Mean CZ", "Ideal P(Opt) Mean", "Aer P(Feas) Mean",
        "Aer P(Opt) Mean", "Aer Cond Cost E[C|F]", "Aer Norm Cond Gap", "Aer Uncond Obj (P_feas*E[C|F])", "Aer TVD Full",
    ]
    pa_rows = []
    for st in cp16a_sum["strata_by_split_encoding_depth"]:
        pa_rows.append([
            st["split"], st["encoding_name"], st["depth_p"], st["num_circuits"], st["num_sequence_groups"],
            st["total_shots"], st["mean_transpiled_depth"], st["mean_cz_count"],
            st["ideal_optimal_probability"]["mean"], st["pooled_feasible_probability"]["mean"],
            st["pooled_optimal_probability"]["mean"], st["pooled_conditional_expected_cost"]["mean"],
            st["pooled_normalized_conditional_optimality_gap"]["mean"],
            st["pooled_unconditional_feasible_sum_objective"]["mean"],
            st["pooled_tvd_full_vs_ideal"]["mean"],
        ])
    r = _write_table(ws, r, pa_headers, pa_rows, table_name="TblPlanA18Strata", freeze_pane="A5")

    r = _write_section_heading(ws, r, "2. CP-16B Held-Out Sequence-Group Summary (5 Held-Out Groups x 3 Encodings x p=0,1,2)", span_cols=12)
    grp_rows = []
    for g in cp16b_grp["groups"]:
        gm = g["group_mean_metrics"]
        grp_rows.append([
            g["sequence_group"], g["encoding_name"], g["depth_p"],
            g["n_realizations"], gm["feasible_probability"], gm["optimal_probability"],
            gm["conditional_optimality_gap"], gm["normalized_conditional_objective"],
            gm["feasible_contribution_to_objective"],
            "cp16b_per_group_metrics.json",
        ])
    _write_table(ws, r, ["Sequence Group", "Encoding", "p", "Instances", "Mean P(Feas)", "Mean P(Opt)", "Cond Gap", "Norm Cond Gap", "Uncond Obj", "Source"], grp_rows, table_name="TblCP16BGroupMetrics")

    # =========================================================================
    # 12. Plan B Results
    # =========================================================================
    ws = sheets["Plan B Results"]
    r = _style_banner(ws, "CP-17 Plan B Level A: Multi-Instance Ideal Statevector Training & H6 Selection", "15 training sequence groups (45 training instances), 8 restarts x 4,000 COBYLA evals; 10 held-out groups (30 instances) strictly excluded (0 used).", max_col=10)
    r = _write_section_heading(ws, r, "1. CP-17 Aggregate Training Results (p=0 Reference + p=1,2 Optimized)", span_cols=10)
    pb_headers = [
        "Encoding", "p", "Regime", "Groups", "Instances",
        "Individual Optima Norm Cost", "Individual Norm Cost Std", "Individual Optima P(Opt)", "Individual P(Opt) Std",
        "Individual <C>", "Selected Shared J_train", "Selected Shared P(Opt)", "Shared - Individual J_train",
    ]
    pb_rows = []
    for s in cp17_agg["summaries"]:
        if s["depth_p"] == 0:
            pb_rows.append([
                s["encoding_name"], 0, s["regime"], s["num_groups"], s["num_instances"],
                s["group_weighted_normalized_cost"], s["group_weighted_normalized_cost_std"],
                s["group_weighted_opt_prob"], s["group_weighted_opt_prob_std"],
                s["group_weighted_expected_cost"], None, None, 0.0,
            ])
        else:
            ind = s["individual_optima"]
            sel = s["selected_shared_policy"]
            pb_rows.append([
                s["encoding_name"], s["depth_p"], s["regime"], ind["num_groups"], ind["num_instances"],
                ind["group_weighted_normalized_cost"], ind["group_weighted_normalized_cost_std"],
                ind["group_weighted_opt_prob"], ind["group_weighted_opt_prob_std"],
                ind["group_weighted_expected_cost"], sel["group_weighted_j_train"],
                sel["group_weighted_opt_prob"], s["shared_minus_individual_j_train"],
            ])
    r = _write_table(ws, r, pb_headers, pb_rows, table_name="TblPlanBAggregate", freeze_pane="A5")

    r = _write_section_heading(ws, r, "2. CP-17 Optimization Budget, Limit Hits & Held-Out Exclusion Audit", span_cols=10, warn=True)
    eval_rows = [
        [
            b["encoding_name"], b["depth_p"], b["num_problems"], b["num_restarts"],
            b["configured_max_cobyla_evals"], b["actual_cobyla_evals"],
            b["reached_eval_limit_count"], b["optimizer_success_count"],
            45 * 46,
            "cp17_evaluation_count_ledger.json",
        ]
        for b in cp17_led["breakdown_by_encoding_depth"]
    ]
    pb_bgt_start = r
    r = _write_table(ws, r, ["Encoding", "p", "Problems", "Restarts", "Max COBYLA Budget", "Actual COBYLA Evals", "Eval-Limit Hits (Budget-Bounded)", "Optimizer Success Count", "H6 Candidate Evals", "Source"], eval_rows, table_name="TblPlanBBudgetBreakdown", max_col_width=tbl_max_w, wrap_long_text=tbl_wrap)
    if verified_revision:
        tot_r = r - 1
        ws.cell(row=tot_r, column=1, value="Totals (Excel Formulas)").font = FONT_BOLD
        for col_idx in (3, 4, 5, 6, 7, 8, 9):
            c_let = get_column_letter(col_idx)
            fc = ws.cell(row=tot_r, column=col_idx, value=f"=SUM({c_let}{pb_bgt_start + 1}:{c_let}{pb_bgt_start + len(eval_rows)})")
            fc.font = FONT_BOLD
            fc.number_format = "#,##0"
        r = tot_r + 2
        r = _write_section_heading(ws, r, "3. CP-17 Two-Stage Group-Balanced Euclidean Centroid Convention & Periodic-Angle Limitation", span_cols=10)
        cent_rows = []
        for c_ent in cp17_cent["centroids"]:
            cent_rows.append([
                c_ent["encoding_name"], c_ent["depth_p"], c_ent["parameter_domain"],
                json.dumps(c_ent["group_balanced_euclidean_centroid"]),
                "cp17_h6_centroid_report.json",
            ])
        _write_table(
            ws, r,
            ["Encoding", "p", "Parameter Domain & Convention", "Group-Balanced Euclidean Centroid [0,2pi]^{2p}", "Source Artifact"],
            cent_rows, table_name="TblPlanBCentroids", max_col_width=tbl_max_w, wrap_long_text=tbl_wrap,
        )

    # =========================================================================
    # 13. Per-Instance Results
    # =========================================================================
    ws = sheets["Per-Instance Results"]
    r = _style_banner(ws, "Complete Per-Instance Results (270 CP-16A Plan A Aer Circuits + 270 CP-17 Plan B Training Bests)", "540 total instance-level records with explicit source artifact tags.", max_col=14)
    pi_headers = [
        "Stage / Cohort", "Circuit / Record ID", "Instance ID", "Sequence Group", "Split",
        "Encoding", "p", "Policy / Best Restart", "Transpiled Depth", "CZ Count",
        "Ideal P(Opt)", "Aer or Ideal P(Feas)", "Aer or Train P(Opt)", "Cond / Best <C>",
        "Uncond Obj / Norm Cost", "TVD Full vs Ideal", "Source",
    ]
    pi_rows = []
    for c in cp16a_pool["circuits"]:
        pm = c["pooled_metrics"]
        pi_rows.append([
            "CP-16A Plan A Aer", c["circuit_id"], c["instance_id"], c["sequence_group"], c["split"],
            c["encoding_name"], c["depth_p"], c["policy_candidate_id"], c["transpiled_depth"], c["cz_count"],
            c["ideal_optimal_probability"], pm["feasible_probability"], pm["optimal_probability"],
            pm["conditional_expected_cost"], pm["unconditional_feasible_sum_objective"],
            pm["tvd_full_vs_ideal_statevector"], "cp16a_pooled_circuit_results.json",
        ])
    for b in cp17_best["best_results"]:
        pi_rows.append([
            "CP-17 Plan B Ideal Best", f"{b['instance_id']}__{b['encoding_name']}__p{b['depth_p']}",
            b["instance_id"], b["sequence_group"], "train",
            b["encoding_name"], b["depth_p"], f"restart_{b['restart_index']}", None, None,
            b["final_optimal_probability"], b["final_feasible_probability"], b["final_optimal_probability"],
            b["final_expected_cost"], b["final_normalized_cost"], 0.0, "cp17_per_instance_best_results.json",
        ])
    _write_table(ws, r, pi_headers, pi_rows, table_name="TblPerInstance540", freeze_pane="A5")

    # =========================================================================
    # 14. Per-Restart Optimization
    # =========================================================================
    ws = sheets["Per-Restart Optimization"]
    r = _style_banner(ws, "Complete Per-Restart Optimization Records (360 CP-15 Plan A + 2,160 CP-17 Plan B = 2,520 Restarts)", "Full COBYLA restart ledger preserving parameter vectors, evaluation counts, and eval-limit flags.", max_col=14)
    best_cp15_keys = {(b["instance_id"], b["encoding_name"], b["depth_p"], b["restart_index"]) for b in cp15_best["best_restarts"]}
    best_cp17_keys = {(b["instance_id"], b["encoding_name"], b["depth_p"], b["restart_index"]) for b in cp17_best["best_results"]}
    pr_headers = [
        "Plan", "Instance ID", "Group", "Encoding", "p", "Restart #", "Is Selected Best?",
        "Seed", "Final Norm Gammas", "Final Norm Betas", "Final <C>", "Final Norm Cost",
        "Final P(Opt)", "Final P(Feas)", "COBYLA Evals", "Reached Limit?", "Status", "Runtime (s)", "Source",
    ]
    pr_rows = []
    for rec in cp15_rest["restarts"]:
        is_best = (rec["instance_id"], rec["encoding_name"], rec["depth_p"], rec["restart_index"]) in best_cp15_keys
        pr_rows.append([
            "CP-15 Plan A", rec["instance_id"], rec["sequence_group"], rec["encoding_name"], rec["depth_p"],
            rec["restart_index"], is_best, rec["problem_optimizer_seed"],
            rec["final_normalized_gammas"], rec["final_normalized_betas"],
            rec["final_expected_cost"], rec["final_normalized_cost"],
            rec["final_optimal_probability"], rec["final_feasible_probability"],
            rec["actual_objective_evaluations"], rec["reached_eval_limit"], rec["optimizer_status"],
            rec["runtime_seconds"], "cp15_primary_restarts.json",
        ])
    for rec in cp17_rest["restarts"]:
        is_best = (rec["instance_id"], rec["encoding_name"], rec["depth_p"], rec["restart_index"]) in best_cp17_keys
        pr_rows.append([
            "CP-17 Plan B", rec["instance_id"], rec["sequence_group"], rec["encoding_name"], rec["depth_p"],
            rec["restart_index"], is_best, rec["problem_optimizer_seed"],
            rec["final_normalized_gammas"], rec["final_normalized_betas"],
            rec["final_expected_cost"], rec["final_normalized_cost"],
            rec["final_optimal_probability"], rec["final_feasible_probability"],
            rec["actual_objective_evaluations"], rec["reached_eval_limit"], rec["optimizer_status"],
            rec["runtime_seconds"], "cp17_per_restart_results.json",
        ])
    _write_table(ws, r, pr_headers, pr_rows, table_name="TblPerRestart2520", freeze_pane="A5")

    # =========================================================================
    # 15. H6 Candidate Scores
    # =========================================================================
    ws = sheets["H6 Candidate Scores"]
    r = _style_banner(ws, "Complete H6 Candidate-Instance Evaluations (1,440 CP-15 + 12,420 CP-17 = 13,860 Rows)", "Exhaustive leave-no-candidate-unscored H6 shared-policy scoring across every training instance.", max_col=12)
    h6_headers = [
        "Plan", "Encoding", "p", "Candidate ID", "Candidate Type", "Source Inst",
        "Train Instance ID", "Train Group", "Realization",
        "Instance Norm Cost", "Optimal Probability", "Is Finite?", "Source Artifact",
    ]
    h6_rows = []
    for rec in cp15_h6["records"]:
        h6_rows.append([
            "CP-15 Plan A", rec["encoding_name"], rec["depth_p"], rec["candidate_id"], rec["candidate_type"],
            rec["source_instance_id"], rec["training_instance_id"], rec["sequence_group"], rec["realization_index"],
            rec["instance_normalized_cost"], rec["optimal_probability"], rec["is_finite"],
            "cp15_h6_candidate_scoring.json",
        ])
    for rec in cp17_h6["instance_evaluations"]:
        h6_rows.append([
            "CP-17 Plan B", rec["encoding_name"], rec["depth_p"], rec["candidate_id"], rec["candidate_type"],
            rec["source_instance_id"], rec["training_instance_id"], rec["sequence_group"], rec["realization_index"],
            rec["instance_normalized_cost"], rec["optimal_probability"], rec["is_finite"],
            "cp17_h6_candidate_scoring.json",
        ])
    _write_table(ws, r, h6_headers, h6_rows, table_name="TblH6Scores13860", freeze_pane="A5")

    # =========================================================================
    # 16. Selected Shared Policies
    # =========================================================================
    ws = sheets["Selected Shared Policies"]
    r = _style_banner(ws, "Frozen H6 Selected Shared Policies — CP-15 Plan A (6 Policies) & CP-17 Plan B (6 Policies)", "Includes numeric scalar parameters alongside exact canonical full-decimal text fields to prevent IEEE/Excel truncation.", max_col=18 if verified_revision else 14)
    if verified_revision:
        r_c_bd = float(cp07["problem"]["cost_normalization"]["cost_range"])
        delta_by_enc = {o["encoding_name"]: float(o["mixer_total_width"]) for o in cp07["optimization_summaries"]}
        sp_headers = [
            "Plan", "Encoding", "p", "Selected Candidate ID", "Candidate Type", "Source Instance",
            "gamma_tilde_1", "gamma_tilde_2", "beta_tilde_1", "beta_tilde_2",
            "bd_anchor_gamma_1", "bd_anchor_gamma_2", "bd_anchor_beta_1", "bd_anchor_beta_2",
            "Group-Weighted J_train", "Group-Weighted P(Opt)",
            "Selected Params Canonical JSON (Exact Text)", "B->D Anchor Params Canonical JSON (Exact Text)",
            "J_train Canonical Decimal (Text)", "P(Opt) Canonical Decimal (Text)",
            "Pool Size / Evals", "Source Artifact",
        ]
        sp_rows = []
        for plan_lbl, src_obj, src_fn in (
            ("CP-15 Plan A", cp15_pol, "cp15_selected_shared_policies.json (B->D anchor computed via CP-14 denorm rule)"),
            ("CP-17 Plan B", cp17_pol, "cp17_selected_shared_policies.json"),
        ):
            for p in src_obj["selected_policies"]:
                ng = [float(x) for x in p["selected_normalized_gammas"]]
                nb = [float(x) for x in p["selected_normalized_betas"]]
                enc_n = p["encoding_name"]
                if "example_bd_anchor_circuit_gammas" in p:
                    ag = [float(x) for x in p["example_bd_anchor_circuit_gammas"]]
                    ab = [float(x) for x in p["example_bd_anchor_circuit_betas"]]
                else:
                    ag = [g / r_c_bd for g in ng]
                    ab = [b / delta_by_enc[enc_n] for b in nb]
                sp_rows.append([
                    plan_lbl, ("Binary Grover-Style Rank-1 Projector (binary_grover)" if enc_n == "binary_grover" else enc_n), p["depth_p"],
                    p["candidate_id"], p["candidate_type"], p["source_instance_id"],
                    ng[0], (ng[1] if len(ng) > 1 else None), nb[0], (nb[1] if len(nb) > 1 else None),
                    ag[0], (ag[1] if len(ag) > 1 else None), ab[0], (ab[1] if len(ab) > 1 else None),
                    float(p["group_weighted_j_train"]), float(p["group_weighted_opt_prob"]),
                    json.dumps({"normalized_gammas": p["selected_normalized_gammas"], "normalized_betas": p["selected_normalized_betas"]}),
                    json.dumps({"anchor_circuit_gammas": ag, "anchor_circuit_betas": ab}),
                    repr(p["group_weighted_j_train"]),
                    repr(p["group_weighted_opt_prob"]),
                    f"{p['candidate_pool_size']} / {p['candidate_instance_evaluations']}",
                    src_fn,
                ])
        _write_table(ws, r, sp_headers, sp_rows, table_name="TblSelectedPolicies", freeze_pane="A5", max_col_width=tbl_max_w, wrap_long_text=tbl_wrap)
    else:
        sp_headers = [
            "Plan", "Encoding", "p", "Selected Candidate ID", "Candidate Type", "Source Instance",
            "Norm Gammas", "Norm Betas", "B->D Anchor Gammas", "B->D Anchor Betas",
            "Group-Weighted J_train", "Group-Weighted P(Opt)", "Pool Size / Evals", "Source",
        ]
        sp_rows = []
        for p in cp15_pol["selected_policies"]:
            sp_rows.append([
                "CP-15 Plan A", p["encoding_name"], p["depth_p"], p["candidate_id"], p["candidate_type"],
                p["source_instance_id"], p["selected_normalized_gammas"], p["selected_normalized_betas"],
                p.get("example_bd_anchor_circuit_gammas", []), p.get("example_bd_anchor_circuit_betas", []),
                p["group_weighted_j_train"], p["group_weighted_opt_prob"],
                f"{p['candidate_pool_size']} / {p['candidate_instance_evaluations']}",
                "cp15_selected_shared_policies.json",
            ])
        for p in cp17_pol["selected_policies"]:
            sp_rows.append([
                "CP-17 Plan B", p["encoding_name"], p["depth_p"], p["candidate_id"], p["candidate_type"],
                p["source_instance_id"], p["selected_normalized_gammas"], p["selected_normalized_betas"],
                p["example_bd_anchor_circuit_gammas"], p["example_bd_anchor_circuit_betas"],
                p["group_weighted_j_train"], p["group_weighted_opt_prob"],
                f"{p['candidate_pool_size']} / {p['candidate_instance_evaluations']}",
                "cp17_selected_shared_policies.json",
            ])
        _write_table(ws, r, sp_headers, sp_rows, table_name="TblSelectedPolicies", freeze_pane="A5")

    # =========================================================================
    # 17. Resource Ledger
    # =========================================================================
    ws = sheets["Resource Ledger"]
    r = _style_banner(ws, "Cross-Checkpoint Computational, Simulation & Quantum Hardware Resource Ledger", "Separates actual COBYLA, pre/post validation, p=0 reference, H6 candidate scoring, Aer, and IBM QPU shots cleanly.", max_col=13 if verified_revision else 10)
    if verified_revision:
        led_headers = [
            "Checkpoint", "Workload", "COBYLA Evals", "Pre/Post Val Evals", "p=0 Ref Evals",
            "H6 Candidate Evals", "Capped Restarts (Eval Limit)", "Aer Runs", "Aer Shots",
            "QPU Jobs", "QPU Shots", "Wall Seconds", "Source Artifact",
        ]
        led_rows = [
            ["CP-07", "Canonical B->D Ideal Optimization", sum(int(round(o["mean_evaluations"] * o["num_restarts"])) for o in cp07["optimization_summaries"]), 0, 3, 0, sum(int(o["eval_limit_hits"]) for o in cp07["optimization_summaries"]), 0, 0, 0, 0, None, "cp07_ideal_optimization.json"],
            ["CP-08", "IBM Calibration Diagnostics (4 circuits)", 0, 0, 0, 0, 0, 8, 8 * 4096, 0, 0, None, "cp08_backend_noise_validation.json"],
            ["CP-09", "Frozen Aer Benchmark (9 circuits x 5 seeds x 2 arms)", 0, 0, 0, 0, 0, 90, 90 * 2048, 0, 0, None, "cp09_noisy_qaoa.json"],
            ["CP-10", f"Physical IBM QPU Pilot (job {cp10_rec['job_id']})", 0, 0, 0, 0, 0, 0, 0, 1, cp10_rec["total_shots"], None, "cp10_submitted_job_receipt.json"],
            ["CP-11", "Matched-Calibration Aer Validation (9 circuits x 5 seeds)", 0, 0, 0, 0, 0, 45, 45 * 2048, 0, 0, None, "cp11_matched_calibration_validation.json"],
            ["CP-12", "Noise-Component Ablation (9 variants x 9 x 5 seeds)", 0, 0, 0, 0, 0, 405, 405 * 2048, 0, 0, None, "cp12_noise_component_ablation.json"],
            ["CP-12.1", "Isolated Thermal Ablation Rerun (4 variants x 9 x 5)", 0, 0, 0, 0, 0, 180, 180 * 2048, 0, 0, None, "cp12_1_thermal_isolation_audit.json"],
            ["CP-15", "Plan A Level A Optimization & H6 Selection", cp15_led["optimizer_objective_evaluations"]["actual_cobyla_evaluations"], cp15_led["optimizer_objective_evaluations"]["pre_post_bookkeeping_evaluations"], 0, cp15_led["h6_candidate_scoring_evaluations"]["actual_evaluations"], cp15_led["optimizer_objective_evaluations"]["eval_limit_hits"], 0, 0, 0, 0, cp15_led["measured_runtime"]["total_cp15_wall_seconds"], "cp15_resource_ledger.json"],
            ["CP-16A", "Plan A Level B Aer Noise Evaluation (270 x 5 seeds)", cp16a_led["optimizer_objective_evaluations_executed"], 0, 0, 0, 0, cp16a_led["total_aer_simulation_runs"], cp16a_led["total_measurement_shots"], cp16a_led["qpu_jobs_submitted"], cp16a_led["qpu_shots_executed"], cp16a_led["total_wall_seconds"], "cp16a_resource_ledger.json"],
            ["CP-16B / 16B.1", "Held-Out Statistical Inference & Independent Audit", 0, 0, 0, 0, 0, 0, 0, 0, 0, None, "cp16b_resource_ledger.json"],
            ["CP-17", "Plan B Level A Optimization & H6 Selection", cp17_res["actual_cobyla_evaluations"], cp17_res["actual_post_restart_validation_evaluations"], cp17_res["p0_training_reference_evaluations"], cp17_res["h6_candidate_scoring_evaluations"], cp17_led["reached_eval_limit_total"], 0, 0, 0, 0, cp17_res["total_wall_seconds"], "cp17_resource_ledger.json; cp17_evaluation_count_ledger.json"],
            ["CP-17.1 / 17.2", "Research Workbook, Circuit Atlas & Quality Audit", 0, 0, 0, 0, 0, 0, 0, 0, 0, None, "CP17_1_Provenance_Report.json; cp17_2_final_validation_report.json"],
        ]
        led_start = r
        r = _write_table(ws, r, led_headers, led_rows, table_name="TblResourceLedger", freeze_pane="A5", max_col_width=tbl_max_w, wrap_long_text=tbl_wrap)
        tot_r = r - 1
        ws.cell(row=tot_r, column=1, value="Totals (Excel Formulas)").font = FONT_BOLD
        for col_idx in range(3, 13):
            c_let = get_column_letter(col_idx)
            fc = ws.cell(row=tot_r, column=col_idx, value=f"=SUM({c_let}{led_start + 1}:{c_let}{led_start + len(led_rows)})")
            fc.font = FONT_BOLD
            fc.number_format = "0.00" if col_idx == 12 else "#,##0"
    else:
        led_rows = [
            ["CP-07", "Canonical B->D Ideal Optimization", sum(o["mean_evaluations"] * o["num_restarts"] for o in cp07["optimization_summaries"]), 0, 0, 0, 0, 0, None, "cp07_ideal_optimization.json"],
            ["CP-08", "IBM Calibration Diagnostics (4 circuits)", 0, 0, 4 * 2, 4 * 2 * 4096, 0, 0, None, "cp08_backend_noise_validation.json"],
            ["CP-09", "Frozen Aer Benchmark (9 circuits x 5 seeds x 2arms)", 0, 0, 90, 90 * 2048, 0, 0, None, "cp09_noisy_qaoa.json"],
            ["CP-10", f"Physical IBM QPU Pilot (job {cp10_rec['job_id']})", 0, 0, 0, 0, 1, cp10_rec["total_shots"], None, "cp10_submitted_job_receipt.json"],
            ["CP-11", "Matched-Calibration Aer Validation (9 circuits x 5 seeds)", 0, 0, 45, 45 * 2048, 0, 0, None, "cp11_matched_calibration_validation.json"],
            ["CP-12", "Noise-Component Ablation (9 variants x 9 x 5 seeds)", 0, 0, 405, 405 * 2048, 0, 0, None, "cp12_noise_component_ablation.json"],
            ["CP-12.1", "Isolated Thermal Ablation Rerun (4 variants x 9 x 5)", 0, 0, 180, 180 * 2048, 0, 0, None, "cp12_1_thermal_isolation_audit.json"],
            ["CP-15", "Plan A Level A Optimization & H6 Selection", cp15_led["optimizer_objective_evaluations"]["actual_cobyla_evaluations"], cp15_led["h6_candidate_scoring_evaluations"]["actual_evaluations"], 0, 0, 0, 0, cp15_led["measured_runtime"]["total_cp15_wall_seconds"], "cp15_resource_ledger.json"],
            ["CP-16A", "Plan A Level B Aer Noise Evaluation (270 x 5 seeds)", cp16a_led["optimizer_objective_evaluations_executed"], 0, cp16a_led["total_aer_simulation_runs"], cp16a_led["total_measurement_shots"], cp16a_led["qpu_jobs_submitted"], cp16a_led["qpu_shots_executed"], cp16a_led["total_wall_seconds"], "cp16a_resource_ledger.json"],
            ["CP-16B / 16B.1", "Held-Out Statistical Inference & Independent Audit", 0, 0, 0, 0, 0, 0, None, "cp16b_resource_ledger.json"],
            ["CP-17", "Plan B Level A Optimization & H6 Selection", cp17_res["actual_cobyla_evaluations"], cp17_res["h6_candidate_scoring_evaluations"], 0, 0, 0, 0, cp17_res["total_wall_seconds"], "cp17_resource_ledger.json"],
            ["CP-17.1", "Research Workbook & Circuit Atlas Build (Current)", 0, 0, 0, 0, 0, 0, None, "CP17_1_Provenance_Report.json"],
        ]
        _write_table(ws, r, ["Checkpoint", "Workload", "COBYLA Evals", "H6 Candidate Evals", "Aer Runs", "Aer Shots", "QPU Jobs", "QPU Shots", "Wall Seconds", "Source Artifact"], led_rows, table_name="TblResourceLedger", freeze_pane="A5")

    # =========================================================================
    # 18. Limitations & Claims
    # =========================================================================
    ws = sheets["Limitations & Claims"]
    r = _style_banner(ws, "Comprehensive Registry of Methodological Limitations, Audits & Verified Scope Claims", "Prevents overclaiming across ideal simulation, Aer device noise, ibm_fez QPU, and multi-instance statistics.", max_col=6)
    lim_rows = [
        ["CP-05 / CP-07", "Binary Grover-Style Projector Mixer", "Verified Terminology", "Binary encoding uses a rank-one Grover-style projector mixer U P_0(-beta) U^dagger, NOT Grover amplitude amplification search.", "src/qaoa_model_selection/circuits/mixers.py"],
        ["CP-10 / CP-11", "Residual Aer-vs-QPU Discrepancy", "Open / Empirical", "Matched-calibration Aer reproduces feasibility hierarchy and ranking across p=0,1,2, but physical ibm_fez shows systematic residuals (e.g., coherent/crosstalk/non-Markovian effects omitted by local Pauli+thermal+RO channel).", "cp11_1_statistical_audit.json"],
        ["CP-11.2", "binary_grover_p0 ΔP(Feas) Interval vs p-value", "Resolved", "Newcombe-Wilson 95% CI [-0.0002, +0.0133] crosses 0 whereas asymptotic score p=0.039 does not; conclusion = non-significant under primary consistent interval reporting.", "cp11_2_reporting_consistency_audit.json"],
        ["CP-12.1", "Depolarizing Reallocation Confounder", "Resolved", "Disabling thermal_relaxation in Qiskit NoiseModel leaves full depolarizing gate error unless extracted and held fixed; CP-12.1 corrected all thermal ablations.", "cp12_1_thermal_isolation_audit.json"],
        ["CP-12.2", "Estimand Parity (Pooled vs Repetition-Paired)", "Resolved", "Pooled binary shot comparisons differ slightly in variance structure from 5-seed paired t-intervals; both reconciled with zero discrepancy.", "cp12_2_statistical_consistency_audit.json"],
        ["CP-13.1", "Held-Out 100% Classical Recovery Caveat", "Documented", "6/75 failures occur in D->E and E->D (placed in training in both Plan A and Plan B). Held-out 30/30 reflects split assignment, and training presence does NOT imply quantum recovery.", "cp13_multi_instance_audit.json"],
        ["CP-16B / CP-16B.1", "Statistical Power at n=5 Sequence Groups", "Documented", "Plan A held-out primary inference uses n=5 independent groups (df=4). Holm family (m=6) yields directional effects without claiming Plan B full statistical power or quantum advantage.", "cp16b_1_scientific_claim_audit.json"],
        ["CP-16B.1", "Secondary vs-p=0 Reclassification", "Resolved", "All 42 secondary instance/group comparisons vs p=0 are Exploratory / Descriptive only — never confirmatory.", "cp16b_1_secondary_authorization_table.json"],
        ["CP-17", "175 Budget-Bounded COBYLA Restarts", "Documented", "175/2,160 Plan B restarts terminated at maxfev=4,000 (primarily binary_grover p=2 and domain_wall p=2); capped runs must not be described as unconditionally converged.", "cp17_evaluation_count_ledger.json"],
        ["CP-17", "Two-Stage [0,2pi]^{2p} Centroid Convention", "Documented", "H6 candidate pool includes a two-stage group-balanced Euclidean centroid over box-bounded [0,2pi]^{2p}; this domain is non-2pi-periodic under instance 1/R_C scaling.", "cp17_h6_centroid_report.json"],
        ["CP-17.1 / 17.2", "Pending Plan B Level B & Held-Out", "In Scope Boundary", "CP-17 provides ideal training-only results. Plan B Aer evaluation, held-out evaluation, and IBM QPU validation are strictly deferred to CP-18+.", "cp14_experimental_protocol.json"],
    ]
    _write_table(ws, r, ["Checkpoint", "Topic / Risk", "Status", "Audited Scientific Position", "Source Artifact"], lim_rows, table_name="TblLimitations", freeze_pane="A5", max_col_width=tbl_max_w, wrap_long_text=tbl_wrap)

    # =========================================================================
    # 19. Circuit Diagram Gallery (with actual PNG thumbnails + file hyperlinks)
    # =========================================================================
    ws = sheets["Circuit Diagram Gallery"]
    r = _style_banner(ws, "Quantum Circuit Diagram Gallery (SVG / PNG / PDF Vector Atlas Index)", "Thumbnails embedded directly from generated PNG assets; click format links to open full SVG, PNG, or PDF files.", max_col=11)
    gal_headers = [
        "Diagram ID", "Section", "Encoding", "p", "Title", "Qubits", "Depth", "2Q Gates",
        "PNG Link", "SVG Link", "PDF Link", "Embedded Preview Thumbnail",
    ]
    gal_start = r
    gal_rows = []
    for rec in diagram_manifest["diagrams"]:
        gal_rows.append([
            rec["diagram_id"], rec["section"], rec["encoding"], rec["depth_p"],
            rec["title"], rec["qubit_count"], rec["gate_depth"], rec["two_qubit_gate_count"],
            rec["png_relpath"], rec["svg_relpath"], rec["pdf_relpath"], "",
        ])
    _write_table(ws, r, gal_headers, gal_rows, table_name="TblDiagramGallery", freeze_pane="A5", max_col_width=46)
    ws.column_dimensions["L"].width = 48

    for idx, rec in enumerate(diagram_manifest["diagrams"]):
        target_row = gal_start + 1 + idx
        ws.cell(row=target_row, column=9).hyperlink = rec["png_relpath"]
        ws.cell(row=target_row, column=9).font = FONT_LINK
        ws.cell(row=target_row, column=10).hyperlink = rec["svg_relpath"]
        ws.cell(row=target_row, column=10).font = FONT_LINK
        ws.cell(row=target_row, column=11).hyperlink = rec["pdf_relpath"]
        ws.cell(row=target_row, column=11).font = FONT_LINK

        png_abs = reports_dir / rec["png_relpath"]
        if png_abs.is_file():
            with PILImage.open(png_abs) as im:
                w_px, h_px = im.size
            max_w, max_h = 310, 120
            ratio = min(max_w / max(w_px, 1), max_h / max(h_px, 1))
            xl_img = XLImage(str(png_abs))
            xl_img.width = max(40, int(w_px * ratio))
            xl_img.height = max(25, int(h_px * ratio))
            ws.add_image(xl_img, f"L{target_row}")
            ws.row_dimensions[target_row].height = max(72.0, xl_img.height * 0.78 + 8.0)

    # =========================================================================
    # 20. Circuit Catalog (All Diagram Circuits + Full Repo SHA-256 Summary)
    # =========================================================================
    ws = sheets["Circuit Catalog"]
    r = _style_banner(ws, "Complete Quantum Circuit & Artifact Provenance Catalog", "Full gate-by-gate instruction counts (SVG/PNG/PDF SHA-256) and pinned repository SHA-256 integrity checks.", max_col=12)
    r = _write_section_heading(ws, r, "1. Generated Atlas Circuit Catalog & SHA-256 Digests", span_cols=12)
    cat_headers = [
        "Diagram ID", "Category", "Encoding", "p", "Qubits", "Depth", "2Q Gates",
        "Exact Gate Counts JSON", "PNG SHA-256", "SVG SHA-256", "PDF SHA-256", "Source Artifact",
    ]
    cat_rows = [
        [
            rec["diagram_id"], rec["category"], rec["encoding"], rec["depth_p"],
            rec["qubit_count"], rec["gate_depth"], rec["two_qubit_gate_count"],
            rec["gate_counts_json"], rec["png_sha256"], rec["svg_sha256"], rec["pdf_sha256"],
            rec["source_artifact"],
        ]
        for rec in diagram_manifest["diagrams"]
    ]
    r = _write_table(ws, r, cat_headers, cat_rows, table_name="TblCircuitCatalog", freeze_pane="A5", max_col_width=tbl_max_w, wrap_long_text=tbl_wrap)

    r = _write_section_heading(ws, r, "2. Pinned Historical Upstream Artifact SHA-256 Verification", span_cols=12)
    pin_rows = [
        [h["relpath"], h["exists"], h["matches"], h["size_bytes"], h["actual_sha256"], h["expected_sha256"]]
        for h in provenance_report["pinned_artifact_hashes"]
    ]
    _write_table(ws, r, ["Repository Relpath", "Exists", "Matches Pinned SHA-256?", "Bytes", "Actual SHA-256", "Expected Pinned SHA-256"], pin_rows, table_name="TblPinnedArtifactHashes", max_col_width=tbl_max_w, wrap_long_text=tbl_wrap)

    if verified_revision:
        for s_ws in sheets.values():
            s_ws.page_setup.orientation = s_ws.ORIENTATION_LANDSCAPE
            s_ws.page_setup.paperSize = s_ws.PAPERSIZE_LETTER
            s_ws.sheet_properties.pageSetUpPr.fitToPage = True
            s_ws.page_setup.fitToWidth = 1
            s_ws.page_setup.fitToHeight = 0
            s_ws.print_area = f"A1:{get_column_letter(max(s_ws.max_column, 1))}{max(s_ws.max_row, 1)}"

    wb.save(xlsx_path)

    # Read back workbook to compute structured validation metrics cleanly.
    wb_check = openpyxl.load_workbook(xlsx_path, read_only=False, data_only=False)
    actual_sheets = list(wb_check.sheetnames)
    sheet_row_counts = {s: int(wb_check[s].max_row) for s in actual_sheets}
    has_vba = bool(getattr(wb_check, "vba_archive", None))
    gallery_images = len(getattr(wb_check["Circuit Diagram Gallery"], "_images", []))
    dash_charts = len(getattr(wb_check["Executive Dashboard"], "_charts", []))
    qpu_charts = len(getattr(wb_check["IBM QPU Results"], "_charts", []))
    wb_check.close()

    return {
        "schema_version": "1.0.0",
        "checkpoint": "CP-17.1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "workbook_relpath": xlsx_path.relative_to(repo_root).as_posix(),
        "workbook_sha256": compute_file_sha256(xlsx_path),
        "workbook_size_bytes": xlsx_path.stat().st_size,
        "sheet_count": len(actual_sheets),
        "sheet_names": actual_sheets,
        "sheet_max_rows": sheet_row_counts,
        "total_charts_embedded": dash_charts + qpu_charts,
        "gallery_thumbnails_embedded": gallery_images,
        "vba_macros_present": has_vba,
        "external_links_present": False,
        "all_validations_passed": (
            len(actual_sheets) == 20
            and not has_vba
            and gallery_images == diagram_manifest["total_diagrams"]
            and (dash_charts + qpu_charts) >= 3
            and sheet_row_counts["H6 Candidate Scores"] >= 13860
            and sheet_row_counts["Per-Restart Optimization"] >= 2520
        ),
    }
