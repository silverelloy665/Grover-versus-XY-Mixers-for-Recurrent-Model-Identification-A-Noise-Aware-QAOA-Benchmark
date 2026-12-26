"""Quantum Circuit Diagram Atlas generator (CP-17.1).

Generates SVG, PNG, and PDF vector diagrams plus a combined multi-page
``Circuit_Diagram_Atlas.pdf`` covering:
1. Encoding & mixer architecture schematics (one-hot XY, domain-wall, binary Grover-style).
2. CP-03 initial-state preparation circuits (logical & decomposed).
3. CP-04 cost phase-separator circuits & switching oracles.
4. CP-05 constraint-preserving mixer circuits (structured & decomposed).
5. Full CP-06 logical QAOA circuits (p = 0, 1, 2) instantiated on canonical
   cp13_B_D_r0 using frozen CP-17 shared-policy parameters.
6. CP-10.3 transpiled IBM ibm_fez hardware circuits loaded directly from QPY
   (compacted strictly to active physical qubits without changing gate operations),
   plus the CP-09 vs CP-10.3 heavy-hex physical layout comparison.
7. CP-08 calibration & diagnostic circuits (|0>, |1>, |+>, Bell pair).

No optimization, Aer simulation, IBM Runtime calls, or QPU jobs are executed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qpy, transpile

from qaoa_model_selection.circuits.cost_layers import build_cost_layer
from qaoa_model_selection.circuits.mixers import (
    build_mixer,
    build_one_hot_xy_mixer,
    build_domain_wall_mixer,
    build_binary_grover_mixer,
)
from qaoa_model_selection.circuits.preparation import (
    build_initial_state_circuit,
    build_single_window_preparation_gate,
)
from qaoa_model_selection.circuits.qaoa import build_qaoa_circuit
from qaoa_model_selection.circuits.switching_oracles import (
    apply_domain_wall_switching_interaction,
    apply_one_hot_switching_interaction,
    build_binary_switching_oracle_circuit,
)
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.reporting.artifact_inventory import compute_file_sha256

# Editorial palette consistent with the CP-17.1 Excel workbook.
PALETTE = {
    "bg_ivory": "#FAF8F4",
    "bg_panel": "#FFFFFF",
    "ink_charcoal": "#1F2421",
    "ink_muted": "#5C635E",
    "sage": "#4F6F52",
    "sage_light": "#E7EFE8",
    "sage_mid": "#8AA88D",
    "terracotta": "#B85D43",
    "terracotta_light": "#F7EAE6",
    "terracotta_mid": "#D88C75",
    "slate": "#7A8288",
    "slate_light": "#ECEAE4",
    "border": "#CFC9BC",
}

QISKIT_MPL_STYLE: dict[str, Any] = {
    "name": "iqp",
    "backgroundcolor": PALETTE["bg_panel"],
    "textcolor": PALETTE["ink_charcoal"],
    "gatetextcolor": PALETTE["ink_charcoal"],
    "subtextcolor": PALETTE["ink_muted"],
    "linecolor": "#454B47",
    "creglinecolor": "#7A8288",
    "gatefacecolor": PALETTE["slate_light"],
    "barrierfacecolor": "#D5D0C5",
    "fontsize": 10,
    "subfontsize": 8,
    "displaycolor": {
        "Prep_one_hot": (PALETTE["sage_light"], PALETTE["ink_charcoal"]),
        "Prep_domain_wall": (PALETTE["sage_light"], PALETTE["ink_charcoal"]),
        "Prep_binary_grover": (PALETTE["sage_light"], PALETTE["ink_charcoal"]),
        "U_prep": (PALETTE["sage_light"], PALETTE["ink_charcoal"]),
        "U_prep_dg": (PALETTE["sage_light"], PALETTE["ink_charcoal"]),
        "U_s5": (PALETTE["sage_light"], PALETTE["ink_charcoal"]),
        "U_s5_dg": (PALETTE["sage_light"], PALETTE["ink_charcoal"]),
        "state_preparation": (PALETTE["sage_light"], PALETTE["ink_charcoal"]),
        "p": ("#F3EFE6", PALETTE["ink_charcoal"]),
        "rz": ("#F3EFE6", PALETTE["ink_charcoal"]),
        "sx": ("#EAE6DD", PALETTE["ink_charcoal"]),
        "x": ("#EAE6DD", PALETTE["ink_charcoal"]),
        "h": ("#EAE6DD", PALETTE["ink_charcoal"]),
        "cp": (PALETTE["terracotta_light"], PALETTE["ink_charcoal"]),
        "cx": (PALETTE["terracotta_light"], PALETTE["ink_charcoal"]),
        "cz": (PALETTE["terracotta_light"], PALETTE["ink_charcoal"]),
        "mcphase": ("#F2D7CE", PALETTE["ink_charcoal"]),
        "xx_plus_yy": (PALETTE["sage_light"], PALETTE["ink_charcoal"]),
        "crx": (PALETTE["sage_light"], PALETTE["ink_charcoal"]),
        "ccrx": (PALETTE["sage_light"], PALETTE["ink_charcoal"]),
        "measure": ("#3B423D", "#FFFFFF"),
    },
}


@dataclass(frozen=True, slots=True)
class DiagramRecord:
    """Metadata and provenance record for a single generated diagram."""

    diagram_id: str
    section: str
    category: str
    encoding: str
    depth_p: int | None
    title: str
    caption: str
    source_artifact: str
    qubit_count: int
    gate_depth: int | None
    two_qubit_gate_count: int | None
    gate_counts_json: str
    svg_relpath: str
    png_relpath: str
    pdf_relpath: str
    svg_sha256: str
    png_sha256: str
    pdf_sha256: str


def _save_figure_all_formats(
    fig: plt.Figure,
    base_dir: Path,
    category: str,
    stem: str,
    reports_root: Path,
    pdf_atlas: PdfPages | None = None,
    dpi: int = 200,
) -> tuple[str, str, str, str, str, str]:
    """Save figure to SVG, PNG, PDF, append page to combined PDF, and compute hashes."""
    cat_dir = base_dir / category
    for sub in ("svg", "png", "pdf"):
        (cat_dir / sub).mkdir(parents=True, exist_ok=True)

    svg_path = cat_dir / "svg" / f"{stem}.svg"
    png_path = cat_dir / "png" / f"{stem}.png"
    pdf_path = cat_dir / "pdf" / f"{stem}.pdf"

    fig.savefig(svg_path, format="svg", bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(png_path, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", facecolor=fig.get_facecolor())

    if pdf_atlas is not None:
        pdf_atlas.savefig(fig, bbox_inches="tight", facecolor=fig.get_facecolor())

    plt.close(fig)

    return (
        svg_path.relative_to(reports_root).as_posix(),
        png_path.relative_to(reports_root).as_posix(),
        pdf_path.relative_to(reports_root).as_posix(),
        compute_file_sha256(svg_path),
        compute_file_sha256(png_path),
        compute_file_sha256(pdf_path),
    )


def _decorate_qiskit_figure(
    circuit: QuantumCircuit,
    title: str,
    subtitle: str,
    footer: str,
    fold: int = 44,
    scale: float = 0.85,
) -> plt.Figure:
    """Render a Qiskit circuit to a crisp styled matplotlib figure with academic framing."""
    raw_fig = circuit.draw(
        output="mpl",
        style=QISKIT_MPL_STYLE,
        fold=fold,
        scale=scale,
        plot_barriers=True,
        idle_wires=False,
    )
    raw_fig.patch.set_facecolor(PALETTE["bg_panel"])
    w_in, h_in = raw_fig.get_size_inches()
    new_w = max(w_in, 8.8)
    scale_f = min(1.75, max(1.0, new_w / 14.0))
    title_fs = 12.0 * scale_f
    sub_fs = 8.6 * scale_f
    foot_fs = 7.6 * scale_f
    top_pad_in = 0.78 * scale_f
    bot_pad_in = 0.45 * scale_f
    new_h = max(h_in + top_pad_in + bot_pad_in, 3.4)
    raw_fig.set_size_inches(new_w, new_h, forward=True)
    raw_fig.subplots_adjust(
        left=0.02,
        right=0.985,
        top=max(0.55, 1.0 - top_pad_in / new_h),
        bottom=min(0.28, bot_pad_in / new_h),
    )

    raw_fig.text(
        0.02,
        1.0 - (0.14 * scale_f) / new_h,
        title,
        fontsize=title_fs,
        fontweight="bold",
        color=PALETTE["ink_charcoal"],
        va="top",
        ha="left",
        family="DejaVu Sans",
    )
    raw_fig.text(
        0.02,
        1.0 - (0.44 * scale_f) / new_h,
        subtitle,
        fontsize=sub_fs,
        color=PALETTE["ink_muted"],
        va="top",
        ha="left",
        family="DejaVu Sans",
    )
    raw_fig.text(
        0.02,
        (0.10 * scale_f) / new_h,
        footer,
        fontsize=foot_fs,
        color=PALETTE["ink_muted"],
        va="bottom",
        ha="left",
        family="DejaVu Sans",
    )
    return raw_fig


def _compact_active_qpy_circuit(full_qc: QuantumCircuit) -> tuple[QuantumCircuit, list[int]]:
    """Extract active physical qubits from a 156Q QPY circuit preserving every instruction."""
    used_indices = sorted(
        {
            full_qc.find_bit(q).index
            for inst in full_qc.data
            if inst.operation.name != "barrier"
            for q in inst.qubits
        }
    )
    index_to_new_pos = {phys_idx: pos for pos, phys_idx in enumerate(used_indices)}

    qregs = [QuantumRegister(1, name=f"q{phys_idx}") for phys_idx in used_indices]
    cregs = (
        [ClassicalRegister(full_qc.num_clbits, name="c")]
        if full_qc.num_clbits > 0
        else []
    )
    compact = QuantumCircuit(*qregs, *cregs, name=full_qc.name)
    for inst in full_qc.data:
        op_name = inst.operation.name
        if op_name == "barrier":
            compact.barrier([compact.qubits[index_to_new_pos[idx]] for idx in used_indices])
            continue
        qargs = [compact.qubits[index_to_new_pos[full_qc.find_bit(q).index]] for q in inst.qubits]
        cargs = [compact.clbits[full_qc.find_bit(c).index] for c in inst.clbits]
        compact.append(inst.operation, qargs, cargs)
    return compact, used_indices


def _two_qubit_count(qc: QuantumCircuit) -> int:
    return int(
        sum(
            1
            for inst in qc.data
            if inst.operation.num_qubits >= 2 and inst.operation.name != "barrier"
        )
    )


def _counts_dict(qc: QuantumCircuit) -> dict[str, int]:
    return {str(k): int(v) for k, v in sorted(qc.count_ops().items())}


def _draw_architecture_schematic(
    encoding_key: str,
) -> tuple[plt.Figure, str, str, str]:
    """Create visually distinct architectural schematic (not Qiskit gate-box string)."""
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    fig.patch.set_facecolor(PALETTE["bg_ivory"])
    ax.set_facecolor(PALETTE["bg_ivory"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    if encoding_key == "one_hot":
        title = "Architecture Schematic 1 — One-Hot Encoding with Path-Graph XY Mixer (10 Qubits)"
        subtitle = "Exact Hamming weight 1 per 5-qubit window register; XX+YY product-formula mixer on A—B—C—D—E path"
        src = "src/qaoa_model_selection/encodings/one_hot.py; src/qaoa_model_selection/circuits/mixers.py"
        codewords = [("A", "10000"), ("B", "01000"), ("C", "00100"), ("D", "00010"), ("E", "00001")]
        nodes_labels = ["A\n10000", "B\n01000", "C\n00100", "D\n00010", "E\n00001"]
        edge_note = "Even edges: (1,2), (3,4)  |  Odd edges: (2,3), (4,5)\nEach XXPlusYY(2*beta) hops |10> <-> |01>"
        subspace_lines = [
            "Qubits: 5 per window x 2 windows = 10 total logical qubits",
            "Per-window valid / total: 5 / 32 (15.625%); 27 invalid Hamming weights",
            "Joint feasible / full Hilbert: 25 / 1,024 (2.441%); 999 invalid states",
            "Initial state: |W_5>_w0 (x) |W_5>_w1 (uniform over 25 feasible assignments)",
            "CP-10.3 ibm_fez subgraph: [140, 141, 142, 143, 144, 145, 136, 123, 124, 122]",
            "Cost phase: single-qubit P(-gamma D[t,m]) + 5 cross-window CP(gamma*gamma_s)",
        ]
        mixer_box_title = "Window Mixer Transition Graph (Product-Form XY Path)"
    elif encoding_key == "domain_wall":
        title = "Architecture Schematic 2 — Domain-Wall Encoding with Conditional-RX Path Mixer (8 Qubits)"
        subtitle = "Monotonic constraint q1 >= q2 >= q3 >= q4 per 4-qubit window; 0 leakage exact path transitions"
        src = "src/qaoa_model_selection/encodings/domain_wall.py; src/qaoa_model_selection/circuits/mixers.py"
        codewords = [("A", "0000"), ("B", "1000"), ("C", "1100"), ("D", "1110"), ("E", "1111")]
        nodes_labels = ["A\n0000", "B\n1000", "C\n1100", "D\n1110", "E\n1111"]
        edge_note = "Transitions flip boundary bit q_{j+1} via CRX / X-CCRX-X\nPreserves q1 >= q2 >= q3 >= q4 identically (P_perp U_M P_F = 0)"
        subspace_lines = [
            "Qubits: 4 per window x 2 windows = 8 total logical qubits",
            "Per-window valid / total: 5 / 16 (31.250%); 11 non-monotonic invalid states",
            "Joint feasible / full Hilbert: 25 / 256 (9.766%); 231 invalid states",
            "Initial state: |DW_5>_w0 (x) |DW_5>_w1 (5 monotonic codewords)",
            "CP-10.3 ibm_fez subgraph: [140, 141, 142, 143, 144, 145, 136, 123]",
            "Cost phase: adjacent domain-wall ZZ indicators + cross-window bilinear equality",
        ]
        mixer_box_title = "Window Mixer Transition Graph (Adjacent Conditional-RX Path)"
    else:
        title = "Architecture Schematic 3 — Binary Encoding with Rank-One Grover-Style Mixer (6 Qubits)"
        subtitle = "Dense 3-bit codewords {000..100}; complete K_5 mixing via rank-1 projector U P_0(-beta) U^dagger (NOT Grover search)"
        src = "src/qaoa_model_selection/encodings/binary_grover.py; src/qaoa_model_selection/circuits/mixers.py"
        codewords = [("A", "000"), ("B", "001"), ("C", "010"), ("D", "011"), ("E", "100")]
        nodes_labels = ["A\n000", "B\n001", "C\n010", "D\n011", "E\n100"]
        edge_note = "Rank-1 projector H_M^BG = |s_5><s_5| mixes all pairs uniformly (K_5)\nUnused codewords {101, 110, 111} stay orthogonal under exact unitary"
        subspace_lines = [
            "Qubits: 3 per window x 2 windows = 6 total logical qubits",
            "Per-window valid / total: 5 / 8 (62.500%); 3 unused states {101, 110, 111}",
            "Joint feasible / full Hilbert: 25 / 64 (39.063%); 39 invalid joint states",
            "Initial state: |s_5>_w0 (x) |s_5>_w1 prepared by U|000>",
            "CP-10.3 ibm_fez subgraph: [140, 141, 142, 143, 144, 145]",
            "Clarification: Rank-one Grover-style QAOA mixer; NOT amplitude amplification search",
        ]
        mixer_box_title = "Window Mixer Transition Graph (All-to-All K_5 via Rank-1 Projector)"

    # Header band
    ax.text(2, 59.5, title, fontsize=13.5, fontweight="bold", color=PALETTE["ink_charcoal"], va="top")
    ax.text(2, 55.8, subtitle, fontsize=9.2, color=PALETTE["ink_muted"], va="top")
    ax.plot([2, 98], [53.2, 53.2], color=PALETTE["border"], lw=1.2)

    # Left panel: Codeword Table & Register Structure
    left_box = mpatches.FancyBboxPatch(
        (2, 23), 42, 28, boxstyle="round,pad=0.6", fc=PALETTE["bg_panel"], ec=PALETTE["border"], lw=1.2
    )
    ax.add_patch(left_box)
    ax.text(4, 49.0, "1. Codewords (MSB-first vs Qiskit LE)", fontsize=10.0, fontweight="bold", color=PALETTE["sage"])
    y_pos = 44.5
    for idx, (lbl, cw) in enumerate(codewords):
        fill = PALETTE["sage_light"] if idx % 2 == 0 else "#F6F4EE"
        row_rect = mpatches.Rectangle((4, y_pos - 1.5), 38, 3.8, fc=fill, ec="none")
        ax.add_patch(row_rect)
        ax.text(5.2, y_pos + 0.3, f"Model {lbl}", fontsize=9.5, fontweight="bold", color=PALETTE["ink_charcoal"], va="center")
        ax.text(18.0, y_pos + 0.3, f"MSB: {cw}", fontsize=9.2, family="DejaVu Sans Mono", color=PALETTE["ink_charcoal"], va="center")
        ax.text(30.5, y_pos + 0.3, f"Qiskit LE: {cw[::-1]}", fontsize=8.8, family="DejaVu Sans Mono", color=PALETTE["ink_muted"], va="center")
        y_pos -= 4.4

    # Right panel: Subspace & Resource Summary
    right_box = mpatches.FancyBboxPatch(
        (47, 23), 51, 28, boxstyle="round,pad=0.6", fc=PALETTE["bg_panel"], ec=PALETTE["border"], lw=1.2
    )
    ax.add_patch(right_box)
    ax.text(49, 49.0, "2. Hilbert Subspace & Hardware Mapping", fontsize=10.5, fontweight="bold", color=PALETTE["terracotta"])
    y_pos = 44.6
    for line in subspace_lines:
        ax.text(49, y_pos, f"- {line}", fontsize=8.7, color=PALETTE["ink_charcoal"], va="center")
        y_pos -= 3.8

    # Bottom panel: Mixer Connectivity Topology
    bot_box = mpatches.FancyBboxPatch(
        (2, 4), 96, 17, boxstyle="round,pad=0.6", fc=PALETTE["bg_panel"], ec=PALETTE["border"], lw=1.2
    )
    ax.add_patch(bot_box)
    ax.text(4, 19.2, f"3. {mixer_box_title}", fontsize=10.5, fontweight="bold", color=PALETTE["ink_charcoal"])

    if encoding_key == "binary_grover":
        xs = [12, 23, 34, 45, 56]
        ys = [11.5, 14.5, 9.0, 14.5, 11.5]
        for i in range(5):
            for j in range(i + 1, 5):
                ax.plot([xs[i], xs[j]], [ys[i], ys[j]], color=PALETTE["terracotta_mid"], lw=1.3, zorder=1)
        for x, y, nlabel in zip(xs, ys, nodes_labels):
            circ = mpatches.Circle((x, y), 2.5, fc=PALETTE["sage_light"], ec=PALETTE["sage"], lw=1.6, zorder=2)
            ax.add_patch(circ)
            ax.text(x, y, nlabel, fontsize=7.6, family="DejaVu Sans Mono", ha="center", va="center", color=PALETTE["ink_charcoal"], zorder=3)
        excl = mpatches.FancyBboxPatch((62.5, 8.2), 14, 7.6, boxstyle="round,pad=0.3", fc=PALETTE["terracotta_light"], ec=PALETTE["terracotta"], ls="--")
        ax.add_patch(excl)
        ax.text(69.5, 12.0, "Unused States\n{101, 110, 111}\nOrthogonal / Uncoupled", fontsize=7.8, ha="center", va="center", color=PALETTE["terracotta"])
        ax.text(79.5, 12.0, edge_note, fontsize=8.0, color=PALETTE["ink_muted"], va="center")
    else:
        xs = [10, 22, 34, 46, 58]
        y = 11.8
        for i in range(4):
            edge_col = PALETTE["sage"] if i % 2 == 0 else PALETTE["terracotta"]
            ax.plot([xs[i] + 2.8, xs[i + 1] - 2.8], [y, y], color=edge_col, lw=2.6, zorder=1)
            ax.text((xs[i] + xs[i + 1]) / 2, y + 2.0, "Even" if i % 2 == 0 else "Odd", fontsize=7.5, color=edge_col, ha="center", fontweight="bold")
        for x, nlabel in zip(xs, nodes_labels):
            circ = mpatches.Circle((x, y), 2.7, fc=PALETTE["sage_light"], ec=PALETTE["sage"], lw=1.7, zorder=2)
            ax.add_patch(circ)
            ax.text(x, y, nlabel, fontsize=8.0, family="DejaVu Sans Mono", ha="center", va="center", color=PALETTE["ink_charcoal"], zorder=3)
        ax.text(64, 11.8, edge_note, fontsize=8.3, color=PALETTE["ink_muted"], va="center")

    ax.text(2, 1.4, f"Source: {src} | CP-17.1 Architecture Atlas", fontsize=7.5, color=PALETTE["ink_muted"])
    return fig, title, subtitle, src


def _draw_heavy_hex_layout_schematic(preflight_json: dict[str, Any]) -> plt.Figure:
    """Draw the CP-09 vs CP-10.3/CP-16A ibm_fez physical qubit mapping comparison."""
    fig, ax = plt.subplots(figsize=(11.8, 6.0))
    fig.patch.set_facecolor(PALETTE["bg_ivory"])
    ax.set_facecolor(PALETTE["bg_ivory"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    ax.text(2, 54.0, "IBM Quantum ibm_fez Physical Subgraph Audit — CP-09/CP-10.2 vs. CP-10.3/CP-16A", fontsize=13, fontweight="bold", color=PALETTE["ink_charcoal"], va="top")
    ax.text(2, 50.6, "Calibration snapshot 2026-12-19T15:40:53Z (backend v1.3.37, 156Q Heron r2). Nested connected prefixes for 6Q, 8Q, and 10Q.", fontsize=8.8, color=PALETTE["ink_muted"], va="top")
    ax.plot([2, 98], [48.2, 48.2], color=PALETTE["border"], lw=1.2)

    audit = preflight_json["physical_layout"]["layout_audit"]
    old_lay = audit["existing_layout"]
    new_lay = audit["best_candidate"]

    # Left: Legacy CP-09/CP-10.2 subgraph
    b1 = mpatches.FancyBboxPatch((2, 8), 46, 38, boxstyle="round,pad=0.6", fc=PALETTE["bg_panel"], ec=PALETTE["terracotta"], lw=1.4)
    ax.add_patch(b1)
    ax.text(4, 44.0, "Historical Subgraph (CP-09 & CP-10.2 Superseded)", fontsize=10.2, fontweight="bold", color=PALETTE["terracotta"])
    ax.text(4, 40.8, f"Layout: {old_lay['layout']}", fontsize=8.2, family="DejaVu Sans Mono", color=PALETTE["ink_charcoal"])
    old_coords = {
        0: (10, 33), 1: (18, 33), 2: (26, 33), 3: (34, 33), 4: (42, 33),
        16: (10, 23), 5: (42, 23), 23: (18, 17), 6: (34, 23), 22: (26, 17),
    }
    old_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 16), (4, 5), (5, 6), (16, 23), (6, 22)]
    for u, v in old_edges:
        ax.plot([old_coords[u][0], old_coords[v][0]], [old_coords[u][1], old_coords[v][1]], color="#B5AEA2", lw=2.0, zorder=1)
    for q, (x, y) in old_coords.items():
        warn = q in (0, 3, 22)
        fc = PALETTE["terracotta_light"] if warn else "#EEECE6"
        ec = PALETTE["terracotta"] if warn else "#7A8288"
        ax.add_patch(mpatches.Circle((x, y), 2.3, fc=fc, ec=ec, lw=1.6, zorder=2))
        ax.text(x, y, f"q{q}", fontsize=7.8, fontweight="bold", ha="center", va="center", color=PALETTE["ink_charcoal"], zorder=3)
    ax.text(4, 12.2, f"Composite Error Score: {old_lay['composite_error_score']:.6f}", fontsize=8.5, fontweight="bold", color=PALETTE["terracotta"])
    ax.text(4, 9.6, f"Mean RO: {old_lay['full_10']['mean_readout_error']:.5f} (max {old_lay['full_10']['max_readout_error']:.5f} @ q22) | Mean CZ: {old_lay['full_10']['mean_cz_error']:.5f}", fontsize=7.7, color=PALETTE["ink_muted"])

    # Right: Authoritative CP-10.3 & CP-16A subgraph
    b2 = mpatches.FancyBboxPatch((52, 8), 46, 38, boxstyle="round,pad=0.6", fc=PALETTE["bg_panel"], ec=PALETTE["sage"], lw=1.6)
    ax.add_patch(b2)
    ax.text(54, 44.0, "Audited Subgraph (CP-10.3 / IBM QPU / CP-16A)", fontsize=10.0, fontweight="bold", color=PALETTE["sage"])
    ax.text(54, 40.8, f"Layout: {new_lay['layout']}", fontsize=8.0, family="DejaVu Sans Mono", color=PALETTE["ink_charcoal"])
    new_coords = {
        140: (58, 34), 141: (66, 34), 142: (74, 34), 143: (82, 34), 144: (90, 34), 145: (94, 26),
        136: (66, 24), 123: (66, 17.5), 124: (76, 17.5), 122: (58, 17.5),
    }
    new_edges = [(140, 141), (141, 142), (142, 143), (143, 144), (144, 145), (141, 136), (136, 123), (123, 124), (123, 122)]
    for u, v in new_edges:
        ax.plot([new_coords[u][0], new_coords[v][0]], [new_coords[u][1], new_coords[v][1]], color=PALETTE["sage_mid"], lw=2.2, zorder=1)
    prefix6 = set(new_lay["layout"][:6])
    prefix8 = set(new_lay["layout"][:8])
    for q, (x, y) in new_coords.items():
        if q in prefix6:
            fc, ec, tag = PALETTE["sage_light"], PALETTE["sage"], "6Q"
        elif q in prefix8:
            fc, ec, tag = "#E5ECEE", "#4A6E7A", "8Q"
        else:
            fc, ec, tag = "#F2EFE8", "#6C6A61", "10Q"
        ax.add_patch(mpatches.Circle((x, y), 2.35, fc=fc, ec=ec, lw=1.7, zorder=2))
        ax.text(x, y + 0.35, f"q{q}", fontsize=7.6, fontweight="bold", ha="center", va="center", color=PALETTE["ink_charcoal"], zorder=3)
        ax.text(x, y - 1.15, tag, fontsize=6.0, ha="center", va="center", color=ec, zorder=3)
    ax.text(54, 12.2, f"Composite Error Score: {new_lay['composite_error_score']:.6f} (~49.1% lower)", fontsize=8.5, fontweight="bold", color=PALETTE["sage"])
    ax.text(54, 9.6, f"Mean RO: {new_lay['full_10']['mean_readout_error']:.5f} (max {new_lay['full_10']['max_readout_error']:.5f}) | Mean CZ: {new_lay['full_10']['mean_cz_error']:.5f}", fontsize=7.7, color=PALETTE["ink_muted"])

    ax.text(2, 3.0, "Prefix Legend: 6Q = Binary Grover [140..145] | 8Q = Domain-Wall [+136,123] | 10Q = One-Hot [+124,122]. Transpiler opt_level=1, seed=42.", fontsize=8.2, color=PALETTE["ink_muted"])
    ax.text(2, 1.0, "Source: results/cp10_qpu_preflight_20261219T154053Z_layout_cp10_3.json | results/cp09_noisy_qaoa.json", fontsize=7.5, color=PALETTE["ink_muted"])
    return fig


def _add_atlas_cover_and_index(
    pdf_atlas: PdfPages,
    entries: list[DiagramRecord],
    timestamp_utc: str,
) -> None:
    """Append title page and compact table-of-contents page (called first on fresh PdfPages)."""
    # Cover page
    fig = plt.figure(figsize=(11.0, 8.5))
    fig.patch.set_facecolor(PALETTE["bg_ivory"])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(PALETTE["bg_ivory"])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.add_patch(mpatches.Rectangle((6, 6), 88, 88, fc=PALETTE["bg_panel"], ec=PALETTE["border"], lw=1.5))
    ax.add_patch(mpatches.Rectangle((6, 80), 88, 14, fc=PALETTE["sage"], ec="none"))
    ax.text(10, 88.5, "QUANTUM CIRCUIT DIAGRAM ATLAS (CP-00 through CP-17)", fontsize=18, fontweight="bold", color="#FFFFFF")
    ax.text(10, 83.2, "Grover versus XY Mixers for Recurrent Model Identification: A Noise-Aware QAOA Benchmark", fontsize=11, color="#E7EFE8")

    summary_lines = [
        "Scope & Provenance Verification:",
        f"- Total verified circuit diagrams & architectural schematics: {len(entries)}",
        "- Canonical Duffing problem: 2 windows (B -> D), 5 models (A..E), switching penalty gamma_s = 0.05",
        "- Logical QAOA anchor instance: cp13_B_D_r0 (dataset seed 42, raw weak-form MSE matrix)",
        "- Full QAOA angles: CP-17 frozen Plan B Level A selected shared policies (p = 0, 1, 2)",
        "- Transpiled hardware circuits: Exact 9 IBM ibm_fez circuits from cp10_compiled_circuits_20261219T154053Z_layout_cp10_3.qpy",
        "- Calibration & noise model baseline: Frozen ibm_fez snapshot (2026-12-19T15:40:53Z; layout [140,141,142,143,144,145,136,123,124,122])",
        "- Physical QPU job reference: dcjahae3bgfs73doqkgg (9 PUBs x 2,048 shots = 18,432 shots)",
        f"- Generated UTC: {timestamp_utc} | Strictly offline synthesis (zero new QPU/Aer/COBYLA calls)",
    ]
    y = 73.0
    for idx, line in enumerate(summary_lines):
        fw = "bold" if idx == 0 else "normal"
        fs = 10.5 if idx == 0 else 9.3
        col = PALETTE["terracotta"] if idx == 0 else PALETTE["ink_charcoal"]
        ax.text(10, y, line, fontsize=fs, fontweight=fw, color=col)
        y -= 4.2

    # Section counts box
    counts: dict[str, int] = {}
    for e in entries:
        counts[e.section] = counts.get(e.section, 0) + 1
    ax.add_patch(mpatches.FancyBboxPatch((10, 14), 80, 20, boxstyle="round,pad=0.6", fc=PALETTE["sage_light"], ec=PALETTE["sage"], lw=1.0))
    ax.text(12, 31.2, "Atlas Sections Included:", fontsize=10.5, fontweight="bold", color=PALETTE["sage"])
    sy = 27.6
    for sec, cnt in counts.items():
        ax.text(13, sy, f"- {sec}: {cnt} figures", fontsize=9.0, color=PALETTE["ink_charcoal"])
        sy -= 2.4

    pdf_atlas.savefig(fig, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Index table page(s), 26 rows per page
    per_page = 26
    for start in range(0, len(entries), per_page):
        chunk = entries[start : start + per_page]
        fig = plt.figure(figsize=(11.0, 8.5))
        fig.patch.set_facecolor(PALETTE["bg_ivory"])
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_facecolor(PALETTE["bg_ivory"])
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")

        page_tag = f"({start // per_page + 1}/{(len(entries) - 1) // per_page + 1})"
        ax.text(4, 95.5, f"Circuit Diagram Atlas — Master Index {page_tag}", fontsize=13.5, fontweight="bold", color=PALETTE["ink_charcoal"])
        ax.plot([4, 96], [93.2, 93.2], color=PALETTE["border"], lw=1.2)
        ax.text(4, 90.8, "ID", fontsize=8.5, fontweight="bold", color=PALETTE["sage"])
        ax.text(13, 90.8, "Section / Encoding", fontsize=8.5, fontweight="bold", color=PALETTE["sage"])
        ax.text(39, 90.8, "Title", fontsize=8.5, fontweight="bold", color=PALETTE["sage"])
        ax.text(81, 90.8, "Qubits / Depth / 2Q", fontsize=8.5, fontweight="bold", color=PALETTE["sage"])

        y = 87.6
        for idx, rec in enumerate(chunk):
            if idx % 2 == 0:
                ax.add_patch(mpatches.Rectangle((3.5, y - 1.1), 93, 2.9, fc=PALETTE["bg_panel"], ec="none"))
            q_info = f"{rec.qubit_count}Q / d={rec.gate_depth if rec.gate_depth is not None else '-'} / 2Q={rec.two_qubit_gate_count if rec.two_qubit_gate_count is not None else '-'}"
            ax.text(4, y, rec.diagram_id, fontsize=7.6, family="DejaVu Sans Mono", color=PALETTE["ink_charcoal"], va="center")
            ax.text(13, y, f"{rec.category} | {rec.encoding}", fontsize=7.6, color=PALETTE["ink_muted"], va="center")
            ax.text(39, y, rec.title[:54], fontsize=7.8, color=PALETTE["ink_charcoal"], va="center")
            ax.text(81, y, q_info, fontsize=7.6, family="DejaVu Sans Mono", color=PALETTE["terracotta"], va="center")
            y -= 3.1

        pdf_atlas.savefig(fig, facecolor=fig.get_facecolor())
        plt.close(fig)


def _enc_display(encoding_key: str) -> str:
    """Human-readable terminology complying with CP-17.2 Grover-style rank-one projector rules."""
    mapping = {
        "one_hot": "One-Hot XY (one_hot)",
        "domain_wall": "Domain-Wall Path (domain_wall)",
        "binary_grover": "Binary Grover-Style Rank-1 Projector (binary_grover)",
    }
    return mapping.get(encoding_key, encoding_key)


def generate_circuit_diagram_atlas(
    repo_root: Path,
    reports_root: Path | None = None,
    *,
    verified_revision: bool = False,
    atlas_pdf_filename: str = "Circuit_Diagram_Atlas.pdf",
) -> dict[str, Any]:
    """Generate the complete SVG/PNG/PDF diagram atlas and combined PDF book."""
    repo_root = repo_root.resolve()
    reports_dir = (reports_root or (repo_root / "reports")).resolve()
    diagrams_dir = reports_dir / "circuit_diagrams"
    diagrams_dir.mkdir(parents=True, exist_ok=True)
    atlas_pdf_path = reports_dir / atlas_pdf_filename
    timestamp_utc = datetime.now(timezone.utc).isoformat()
    disp = _enc_display if verified_revision else (lambda k: k)

    # Load immutable upstream inputs.
    cp13_manifest = json.loads(
        (repo_root / "data/multi_instance_cp13/manifest.json").read_text(encoding="utf-8")
    )
    anchor_idx = next(
        i for i, inst in enumerate(cp13_manifest["instances"]) if inst["instance_id"] == "cp13_B_D_r0"
    )
    anchor_inst = cp13_manifest["instances"][anchor_idx]
    with np.load(repo_root / "data/multi_instance_cp13/dataset_arrays.npz") as npz_data:
        anchor_cost = np.asarray(npz_data["raw_costs"][anchor_idx], dtype=np.float64)
    gamma_s = float(anchor_inst["switching_penalty"])

    cp17_policies_data = json.loads(
        (repo_root / "results/cp17_plan_b_level_a/cp17_selected_shared_policies.json").read_text(encoding="utf-8")
    )
    cp17_policies = {
        (p["encoding_name"], int(p["depth_p"])): p
        for p in cp17_policies_data["selected_policies"]
    }
    preflight_cp10_3 = json.loads(
        (repo_root / "results/cp10_qpu_preflight_20261219T154053Z_layout_cp10_3.json").read_text(encoding="utf-8")
    )
    cp08_diag = json.loads(
        (repo_root / "results/cp08_backend_noise_validation.json").read_text(encoding="utf-8")
    )

    encodings = (
        ("one_hot", OneHotEncoding()),
        ("domain_wall", DomainWallEncoding()),
        ("binary_grover", BinaryGroverEncoding()),
    )

    # First collect all rendered individual figures & metadata so cover/index precede pages in final PDF.
    records: list[DiagramRecord] = []
    # Temporary staging PDF pages? Wait: matplotlib PdfPages appends only, so build all figures cleanly?
    # Better: build figures sequentially into PdfPages OR write cover+index after collecting metadata by drawing
    # cover/index from pre-computed metadata or two-pass? Two-pass figure draw takes <2s or we simply generate
    # each individual diagram first into svg/png/pdf, and merge? Wait: pypdf isn't installed, so a two-pass or
    # direct Cover -> Sections works cleanly if we build the metadata manifest list cleanly! Even simpler:
    # draw individual figures into svg/png/pdf now, OR build a lightweight second pass over only figure objects?
    # Wait: holding 44 figures in memory takes ~40MB RAM max (only while writing PdfPages) OR even cleaner:
    # pre-build metadata list, write Cover + Index to PdfPages, then iterate sections saving svg/png/pdf + pdf_atlas.savefig(fig) and closing each fig immediately!
    # Wait: to know page metrics (depth, 2Q counts) for Cover + Index beforehand is trivial because Qiskit gate counts & depths are computed before rendering!
    # Let's do a clean builder list of callables `(diagram_id, meta, draw_fn)` -> compute meta first (instant!) -> write Cover + Index -> draw & save each diagram one-by-one freeing memory immediately!

    planned_specs: list[tuple[dict[str, Any], Any]] = []

    # --- 1. Architecture Schematics (3) ---
    for idx, (enc_key, enc_obj) in enumerate(encodings, start=1):
        meta = {
            "diagram_id": f"ARCH-{idx:02d}",
            "section": "1. Architecture Schematics",
            "category": "architecture",
            "encoding": enc_key,
            "depth_p": None,
            "title": f"Encoding Architecture Schematic: {disp(enc_key)}",
            "source_artifact": f"src/qaoa_model_selection/encodings/{enc_key}.py",
            "qubit_count": enc_obj.qubits_per_window * 2,
            "gate_depth": None,
            "two_qubit_gate_count": None,
            "gate_counts_json": "{}",
            "stem": f"arch_{enc_key}",
        }
        planned_specs.append((meta, lambda ek=enc_key: _draw_architecture_schematic(ek)[0]))

    # --- 2. State Preparation Circuits (6: 3 logical + 3 decomposed single-window) ---
    prep_counter = 1
    for enc_key, enc_obj in encodings:
        prep_art = build_initial_state_circuit(enc_obj, num_windows=2)
        qc_log = prep_art.circuit
        meta_log = {
            "diagram_id": f"PREP-{prep_counter:02d}",
            "section": "2. Initial-State Preparation (CP-03)",
            "category": "state_preparation",
            "encoding": enc_key,
            "depth_p": None,
            "title": f"Initial-State Preparation (2 Windows, Composite): {disp(enc_key)}",
            "source_artifact": "src/qaoa_model_selection/circuits/preparation.py",
            "qubit_count": qc_log.num_qubits,
            "gate_depth": int(qc_log.depth()),
            "two_qubit_gate_count": _two_qubit_count(qc_log),
            "gate_counts_json": json.dumps(_counts_dict(qc_log)),
            "stem": f"prep_{enc_key}_logical",
        }
        planned_specs.append(
            (
                meta_log,
                lambda qc=qc_log, ek=enc_key: _decorate_qiskit_figure(
                    qc,
                    title=f"CP-03 Initial-State Preparation — {disp(ek)} (2 Windows, Composite Block)",
                    subtitle=f"Uniform equal superposition over 25 joint feasible codewords | Qubits={qc.num_qubits}, Depth={qc.depth()}",
                    footer="Source: src/qaoa_model_selection/circuits/preparation.py | Exact StatePreparation gate blocks on w0 and w1",
                    fold=40,
                ),
            )
        )
        prep_counter += 1

        u_gate, _ = build_single_window_preparation_gate(enc_obj)
        single_qc = QuantumCircuit(enc_obj.qubits_per_window, name=f"prep_1w_{enc_key}")
        single_qc.append(u_gate, list(range(enc_obj.qubits_per_window)))
        decomp_qc = transpile(single_qc, basis_gates=["rz", "sx", "x", "cx"], optimization_level=0)
        meta_dec = {
            "diagram_id": f"PREP-{prep_counter:02d}",
            "section": "2. Initial-State Preparation (CP-03)",
            "category": "state_preparation",
            "encoding": enc_key,
            "depth_p": None,
            "title": f"Initial-State Preparation Decomposition (Single Window): {disp(enc_key)}",
            "source_artifact": "src/qaoa_model_selection/circuits/preparation.py",
            "qubit_count": decomp_qc.num_qubits,
            "gate_depth": int(decomp_qc.depth()),
            "two_qubit_gate_count": _two_qubit_count(decomp_qc),
            "gate_counts_json": json.dumps(_counts_dict(decomp_qc)),
            "stem": f"prep_{enc_key}_decomposed_1w",
        }
        planned_specs.append(
            (
                meta_dec,
                lambda qc=decomp_qc, ek=enc_key: _decorate_qiskit_figure(
                    qc,
                    title=f"CP-03 Single-Window State Preparation Decomposition — {disp(ek)}",
                    subtitle=f"Basis [rz, sx, x, cx] (opt_level=0) applied identically to w0 and w1 | Qubits={qc.num_qubits}, Depth={qc.depth()}, 2Q={_two_qubit_count(qc)}",
                    footer=f"Gate counts (1 window): {_counts_dict(qc)} | Source: preparation.py",
                    fold=52 if verified_revision else 34,
                ),
            )
        )
        prep_counter += 1

    # --- 3. Cost Phase Separators & Switching Oracles (6: 3 complete cost layers + 3 switching oracles) ---
    cost_counter = 1
    for enc_key, enc_obj in encodings:
        pol_p1 = cp17_policies[(enc_key, 1)]
        gamma1 = float(pol_p1["example_bd_anchor_circuit_gammas"][0])
        cost_art = build_cost_layer(enc_obj, anchor_cost, gamma_s, gamma1)
        qc_c = cost_art.circuit
        meta_c = {
            "diagram_id": f"COST-{cost_counter:02d}",
            "section": "3. Cost Hamiltonians & Switching Oracles (CP-04)",
            "category": "cost_layers",
            "encoding": enc_key,
            "depth_p": 1,
            "title": f"Complete Cost Layer U_C(gamma_1): {disp(enc_key)}",
            "source_artifact": "src/qaoa_model_selection/circuits/cost_layers.py",
            "qubit_count": qc_c.num_qubits,
            "gate_depth": int(qc_c.depth()),
            "two_qubit_gate_count": _two_qubit_count(qc_c),
            "gate_counts_json": json.dumps(_counts_dict(qc_c)),
            "stem": f"cost_{enc_key}_logical",
        }
        planned_specs.append(
            (
                meta_c,
                lambda qc=qc_c, ek=enc_key, g1=gamma1: _decorate_qiskit_figure(
                    qc,
                    title=f"CP-04 Complete Cost Unitary U_C(gamma_1) — {disp(ek)}",
                    subtitle=f"Instantiated on cp13_B_D_r0 (gamma_s=0.05) with CP-17 p=1 angle gamma_1={g1:.6f} | Q={qc.num_qubits}, Depth={qc.depth()}, 2Q={_two_qubit_count(qc)}",
                    footer=f"Gate counts: {_counts_dict(qc)} | Source: cost_layers.py",
                    fold=40,
                ),
            )
        )
        cost_counter += 1

        # Standalone switching oracle circuit
        if enc_key == "one_hot":
            r0 = QuantumRegister(5, "w0")
            r1 = QuantumRegister(5, "w1")
            orc_qc = QuantumCircuit(r0, r1, name="one_hot_switching_oracle")
            apply_one_hot_switching_interaction(orc_qc, r0, r1, gamma_s, gamma1)
        elif enc_key == "domain_wall":
            r0 = QuantumRegister(4, "w0")
            r1 = QuantumRegister(4, "w1")
            orc_qc = QuantumCircuit(r0, r1, name="domain_wall_switching_oracle")
            apply_domain_wall_switching_interaction(orc_qc, r0, r1, gamma_s, gamma1)
        else:
            orc_qc = build_binary_switching_oracle_circuit(gamma_s, gamma1, num_qubits_per_window=3)

        meta_o = {
            "diagram_id": f"COST-{cost_counter:02d}",
            "section": "3. Cost Hamiltonians & Switching Oracles (CP-04)",
            "category": "cost_layers",
            "encoding": enc_key,
            "depth_p": 1,
            "title": f"Cross-Window Switching Oracle: {disp(enc_key)}",
            "source_artifact": "src/qaoa_model_selection/circuits/switching_oracles.py",
            "qubit_count": orc_qc.num_qubits,
            "gate_depth": int(orc_qc.depth()),
            "two_qubit_gate_count": _two_qubit_count(orc_qc),
            "gate_counts_json": json.dumps(_counts_dict(orc_qc)),
            "stem": f"cost_{enc_key}_switching_oracle",
        }
        planned_specs.append(
            (
                meta_o,
                lambda qc=orc_qc, ek=enc_key, g1=gamma1: _decorate_qiskit_figure(
                    qc,
                    title=f"CP-04 Cross-Window Switching Penalty Oracle exp(-i gamma_1 gamma_s 1[s_0!=s_1]) — {disp(ek)}",
                    subtitle=f"gamma_s=0.05, gamma_1={g1:.6f} | Q={qc.num_qubits}, Depth={qc.depth()}, 2Q={_two_qubit_count(qc)}",
                    footer=f"Gate counts: {_counts_dict(qc)} | Source: switching_oracles.py",
                    fold=40,
                ),
            )
        )
        cost_counter += 1

    # --- 4. Constraint-Preserving Mixers (6: 3 structured + 3 1-window decomposed) ---
    mix_counter = 1
    for enc_key, enc_obj in encodings:
        # In verified revision, use CP-17 p=2 layer-1 non-zero mixer angle so domain_wall / binary / one_hot render full transitions.
        mixer_src_depth = 2 if verified_revision else 1
        pol_mix = cp17_policies[(enc_key, mixer_src_depth)]
        beta1 = float(pol_mix["example_bd_anchor_circuit_betas"][0])
        mix_art = build_mixer(enc_obj, beta=beta1, num_windows=2, trotter_steps=1)
        qc_m = mix_art.circuit
        meta_m = {
            "diagram_id": f"MIX-{mix_counter:02d}",
            "section": "4. Constraint-Preserving Mixers (CP-05)",
            "category": "mixers",
            "encoding": enc_key,
            "depth_p": mixer_src_depth,
            "title": f"Constraint-Preserving Mixer U_M(beta_1) (2 Windows): {disp(enc_key)}",
            "source_artifact": "src/qaoa_model_selection/circuits/mixers.py",
            "qubit_count": qc_m.num_qubits,
            "gate_depth": int(qc_m.depth()),
            "two_qubit_gate_count": _two_qubit_count(qc_m),
            "gate_counts_json": json.dumps(_counts_dict(qc_m)),
            "stem": f"mixer_{enc_key}_structured",
        }
        planned_specs.append(
            (
                meta_m,
                lambda qc=qc_m, ek=enc_key, b1=beta1, meth=mix_art.method, md=mixer_src_depth: _decorate_qiskit_figure(
                    qc,
                    title=f"CP-05 Constraint-Preserving Mixer U_M(beta_1) — {disp(ek)}",
                    subtitle=f"Method: {meth} | Non-zero CP-17 p={md} layer-1 beta_1={b1:.6f} | Q={qc.num_qubits}, Depth={qc.depth()}, 2Q={_two_qubit_count(qc)}",
                    footer=f"Gate counts: {_counts_dict(qc)} | Subspace leakage P_perp U_M P_F = 0 verified in CP-05",
                    fold=44 if verified_revision else 40,
                ),
            )
        )
        mix_counter += 1

        # 1-window decomposed mixer
        if isinstance(enc_obj, OneHotEncoding):
            m1 = build_one_hot_xy_mixer(enc_obj, beta=beta1, num_windows=1).circuit
        elif isinstance(enc_obj, DomainWallEncoding):
            m1 = build_domain_wall_mixer(enc_obj, beta=beta1, num_windows=1).circuit
        else:
            m1 = build_binary_grover_mixer(enc_obj, beta=beta1, num_windows=1).circuit
        m1_dec = transpile(m1, basis_gates=["rz", "sx", "x", "cx"], optimization_level=0)
        meta_md = {
            "diagram_id": f"MIX-{mix_counter:02d}",
            "section": "4. Constraint-Preserving Mixers (CP-05)",
            "category": "mixers",
            "encoding": enc_key,
            "depth_p": mixer_src_depth,
            "title": f"Mixer Decomposition (Single Window, [rz,sx,x,cx]): {disp(enc_key)}",
            "source_artifact": "src/qaoa_model_selection/circuits/mixers.py",
            "qubit_count": m1_dec.num_qubits,
            "gate_depth": int(m1_dec.depth()),
            "two_qubit_gate_count": _two_qubit_count(m1_dec),
            "gate_counts_json": json.dumps(_counts_dict(m1_dec)),
            "stem": f"mixer_{enc_key}_decomposed_1w",
        }
        planned_specs.append(
            (
                meta_md,
                lambda qc=m1_dec, ek=enc_key, b1=beta1: _decorate_qiskit_figure(
                    qc,
                    title=f"CP-05 Single-Window Mixer Basis Decomposition — {disp(ek)}",
                    subtitle=f"Basis [rz, sx, x, cx] (opt_level=0) | beta_1={b1:.6f} | Q={qc.num_qubits}, Depth={qc.depth()}, 2Q={_two_qubit_count(qc)}",
                    footer=f"Gate counts (1 window): {_counts_dict(qc)} | Applied identically to w0 and w1",
                    fold=52 if verified_revision else 40,
                ),
            )
        )
        mix_counter += 1

    # --- 5. Full Logical QAOA Circuits (9: p=0,1,2 x 3 encodings on cp13_B_D_r0) ---
    qaoa_counter = 1
    for enc_key, enc_obj in encodings:
        for depth_p in (0, 1, 2):
            if depth_p == 0:
                gammas: tuple[float, ...] = ()
                betas: tuple[float, ...] = ()
                pol_note = "p=0 parameter-free uniform feasible initial state"
            else:
                pol = cp17_policies[(enc_key, depth_p)]
                gammas = tuple(float(g) for g in pol["example_bd_anchor_circuit_gammas"])
                betas = tuple(float(b) for b in pol["example_bd_anchor_circuit_betas"])
                pol_note = (
                    f"CP-17 policy {pol['candidate_id']} | gammas={[round(g, 5) for g in gammas]}, "
                    f"betas={[round(b, 5) for b in betas]}"
                )
                if verified_revision and depth_p == 1 and abs(betas[0]) < 1e-12:
                    pol_note += " (beta_1~0 -> U_M reduces to I)"
                elif verified_revision and depth_p == 2 and len(gammas) > 1 and abs(gammas[1]) < 1e-12:
                    pol_note += " (gamma_2=0 -> layer-2 U_C reduces to I)"
            qaoa_art = build_qaoa_circuit(
                encoding=enc_obj,
                cost_matrix=anchor_cost,
                switching_penalty=gamma_s,
                gammas=gammas,
                betas=betas,
                trotter_steps=1,
            )
            full_qc = qaoa_art.circuit.copy(name=f"qaoa_{enc_key}_p{depth_p}_logical")
            full_qc.measure_all(inplace=True)
            meta_q = {
                "diagram_id": f"QAOA-{qaoa_counter:02d}",
                "section": "5. Full Logical QAOA Circuits (CP-06 / CP-17)",
                "category": "qaoa_full_circuits",
                "encoding": enc_key,
                "depth_p": depth_p,
                "title": f"Full Logical QAOA Circuit (p={depth_p}): {disp(enc_key)}",
                "source_artifact": "src/qaoa_model_selection/circuits/qaoa.py; results/cp17_plan_b_level_a/cp17_selected_shared_policies.json",
                "qubit_count": full_qc.num_qubits,
                "gate_depth": int(full_qc.depth()),
                "two_qubit_gate_count": _two_qubit_count(full_qc),
                "gate_counts_json": json.dumps(_counts_dict(full_qc)),
                "stem": f"qaoa_{enc_key}_p{depth_p}_logical",
            }
            planned_specs.append(
                (
                    meta_q,
                    lambda qc=full_qc, ek=enc_key, dp=depth_p, pn=pol_note: _decorate_qiskit_figure(
                        qc,
                        title=f"Full Logical QAOA Circuit — {disp(ek)}, depth p={dp} (cp13_B_D_r0, gamma_s=0.05)",
                        subtitle=f"{pn} | Q={qc.num_qubits}, Depth={qc.depth()}, 2Q={_two_qubit_count(qc)}",
                        footer=f"Gate counts: {_counts_dict(qc)} | U_M(beta_p)U_C(gamma_p)...|psi_0> + computational measurement",
                        fold=44,
                    ),
                )
            )
            qaoa_counter += 1

    # --- 6. Transpiled Hardware Circuits (1 layout + 9 exact CP-10.3 QPY circuits) ---
    layout_meta = {
        "diagram_id": "HW-00",
        "section": "6. Transpiled IBM Quantum Hardware Circuits (CP-10.3)",
        "category": "transpiled_hardware",
        "encoding": "all_three",
        "depth_p": None,
        "title": "IBM Quantum ibm_fez Physical Subgraph Layout Audit (CP-09 vs CP-10.3)",
        "source_artifact": "results/cp10_qpu_preflight_20261219T154053Z_layout_cp10_3.json",
        "qubit_count": 10,
        "gate_depth": None,
        "two_qubit_gate_count": None,
        "gate_counts_json": "{}",
        "stem": "layout_ibm_fez_cp09_vs_cp10_3",
    }
    planned_specs.append((layout_meta, lambda p=preflight_cp10_3: _draw_heavy_hex_layout_schematic(p)))

    qpy_path = repo_root / "results/cp10_compiled_circuits_20261219T154053Z_layout_cp10_3.qpy"
    with qpy_path.open("rb") as handle:
        qpy_circuits = qpy.load(handle)

    for hw_idx, full_hw_qc in enumerate(qpy_circuits, start=1):
        compact_qc, used_phys = _compact_active_qpy_circuit(full_hw_qc)
        parts = full_hw_qc.name.removeprefix("qaoa_").rsplit("_p", 1)
        enc_key = parts[0]
        dp = int(parts[1])
        cz_cnt = int(full_hw_qc.count_ops().get("cz", 0))
        meta_hw = {
            "diagram_id": f"HW-{hw_idx:02d}",
            "section": "6. Transpiled IBM Quantum Hardware Circuits (CP-10.3)",
            "category": "transpiled_hardware",
            "encoding": enc_key,
            "depth_p": dp,
            "title": f"Compiled ibm_fez QPY Circuit (p={dp}): {disp(enc_key)}",
            "source_artifact": "results/cp10_compiled_circuits_20261219T154053Z_layout_cp10_3.qpy",
            "qubit_count": len(used_phys),
            "gate_depth": int(full_hw_qc.depth()),
            "two_qubit_gate_count": cz_cnt,
            "gate_counts_json": json.dumps(_counts_dict(full_hw_qc)),
            "stem": f"hw_ibm_fez_{enc_key}_p{dp}",
        }
        planned_specs.append(
            (
                meta_hw,
                lambda qc=compact_qc, fqc=full_hw_qc, up=used_phys, ek=enc_key, dpv=dp: _decorate_qiskit_figure(
                    qc,
                    title=f"IBM ibm_fez Compiled Hardware Circuit — {disp(ek)}, p={dpv} (Active Qubits {len(up)} of 156)",
                    subtitle=f"Physical qubits: {up} | Native Heron [rz, sx, x, cz] | Transpiled depth={fqc.depth()}, CZ={int(fqc.count_ops().get('cz', 0))}",
                    footer=f"Exact 156Q QPY op counts: {_counts_dict(fqc)} | Job dcjahae3bgfs73doqkgg (opt_level=1, seed=42; idle wires hidden cleanly)",
                    fold=(76 if verified_revision else 64) if int(fqc.depth()) > 250 else 44,
                    scale=(0.55 if verified_revision else 0.58) if int(fqc.depth()) > 250 else 0.78,
                ),
            )
        )

    # --- 7. Calibration & Diagnostic Circuits (4 from CP-08) ---
    diag_q0 = int(cp08_diag["selected_physical_pair"][0])
    diag_q1 = int(cp08_diag["selected_physical_pair"][1])
    diag_specs = [
        ("prep_zero", f"Diagnostic |0> Calibration Readout on q{diag_q0}", (diag_q0,), [("measure", 0, 0)]),
        ("prep_one", f"Diagnostic |1> Calibration (X + Measure) on q{diag_q0}", (diag_q0,), [("x", 0), ("measure", 0, 0)]),
        ("prep_plus", f"Diagnostic |+> Hadamard Basis Calibration on q{diag_q0}", (diag_q0,), [("rz_sx_rz", 0), ("measure", 0, 0)]),
        ("bell_pair", f"Diagnostic Bell Pair (|00>+|11>)/sqrt(2) on (q{diag_q0}, q{diag_q1})", (diag_q0, diag_q1), [("bell", 0, 1)]),
    ]
    diag_by_name = {d["name"]: d for d in cp08_diag["diagnostics"]}
    for d_idx, (d_name, d_title, d_phys, ops_kind) in enumerate(diag_specs, start=1):
        d_rec = diag_by_name[d_name]
        if len(d_phys) == 1:
            qreg = QuantumRegister(1, f"q{d_phys[0]}")
            creg = ClassicalRegister(1, "c")
            dqc = QuantumCircuit(qreg, creg, name=d_name)
            for tag in ops_kind:
                if tag[0] == "x":
                    dqc.x(qreg[0])
                elif tag[0] == "rz_sx_rz":
                    dqc.rz(np.pi / 2, qreg[0])
                    dqc.sx(qreg[0])
                    dqc.rz(np.pi / 2, qreg[0])
                elif tag[0] == "measure":
                    dqc.measure(qreg[0], creg[0])
        else:
            qr0 = QuantumRegister(1, f"q{d_phys[0]}")
            qr1 = QuantumRegister(1, f"q{d_phys[1]}")
            creg = ClassicalRegister(2, "c")
            dqc = QuantumCircuit(qr0, qr1, creg, name=d_name)
            dqc.rz(np.pi / 2, qr0[0])
            dqc.sx(qr0[0])
            dqc.rz(np.pi / 2, qr0[0])
            dqc.rz(np.pi / 2, qr1[0])
            dqc.sx(qr1[0])
            dqc.rz(np.pi / 2, qr1[0])
            dqc.cz(qr0[0], qr1[0])
            dqc.rz(np.pi / 2, qr1[0])
            dqc.sx(qr1[0])
            dqc.rz(np.pi / 2, qr1[0])
            dqc.measure([qr0[0], qr1[0]], [creg[0], creg[1]])

        tvd = float(d_rec["metrics"]["tvd_noisy_vs_exact_theory"])
        meta_d = {
            "diagram_id": f"DIAG-{d_idx:02d}",
            "section": "7. Calibration & Diagnostic Circuits (CP-08)",
            "category": "diagnostics",
            "encoding": "calibration",
            "depth_p": None,
            "title": d_title,
            "source_artifact": "results/cp08_backend_noise_validation.json",
            "qubit_count": len(d_phys),
            "gate_depth": int(d_rec["transpiled_depth"]),
            "two_qubit_gate_count": int(d_rec["transpiled_gate_counts"].get("cz", 0)),
            "gate_counts_json": json.dumps(d_rec["transpiled_gate_counts"]),
            "stem": f"diag_{d_name}",
        }
        planned_specs.append(
            (
                meta_d,
                lambda qc=dqc, dt=d_title, dr=d_rec, tvdv=tvd: _decorate_qiskit_figure(
                    qc,
                    title=f"CP-08 {dt}",
                    subtitle=f"Shots={dr['shots']}, seed={dr['seed']}, TVD vs exact={tvdv:.6f} | Transpiled depth={dr['transpiled_depth']}",
                    footer=f"CP-08 recorded gate counts (156Q): {dr['transpiled_gate_counts']} | Source: cp08_backend_noise_validation.json",
                    fold=32,
                ),
            )
        )

    # Render placeholder DiagramRecord metadata for Cover + Index before writing pages.
    preview_records = [
        DiagramRecord(
            diagram_id=m["diagram_id"],
            section=m["section"],
            category=m["category"],
            encoding=m["encoding"],
            depth_p=m["depth_p"],
            title=m["title"],
            caption=m["title"],
            source_artifact=m["source_artifact"],
            qubit_count=m["qubit_count"],
            gate_depth=m["gate_depth"],
            two_qubit_gate_count=m["two_qubit_gate_count"],
            gate_counts_json=m["gate_counts_json"],
            svg_relpath="",
            png_relpath="",
            pdf_relpath="",
            svg_sha256="",
            png_sha256="",
            pdf_sha256="",
        )
        for m, _ in planned_specs
    ]

    with PdfPages(atlas_pdf_path) as pdf_atlas:
        _add_atlas_cover_and_index(pdf_atlas, preview_records, timestamp_utc)

        for m, draw_fn in planned_specs:
            fig = draw_fn()
            # Keep PNG dpi slightly lighter (150 dpi) for deep folded hardware circuits to keep file size reasonable
            dpi = 140 if (m["category"] == "transpiled_hardware" and (m["gate_depth"] or 0) > 250) else 200
            svg_rel, png_rel, pdf_rel, svg_sha, png_sha, pdf_sha = _save_figure_all_formats(
                fig=fig,
                base_dir=diagrams_dir,
                category=m["category"],
                stem=m["stem"],
                reports_root=reports_dir,
                pdf_atlas=pdf_atlas,
                dpi=dpi,
            )
            records.append(
                DiagramRecord(
                    diagram_id=m["diagram_id"],
                    section=m["section"],
                    category=m["category"],
                    encoding=m["encoding"],
                    depth_p=m["depth_p"],
                    title=m["title"],
                    caption=f"{m['title']} (Q={m['qubit_count']}, depth={m['gate_depth']}, 2Q={m['two_qubit_gate_count']})",
                    source_artifact=m["source_artifact"],
                    qubit_count=m["qubit_count"],
                    gate_depth=m["gate_depth"],
                    two_qubit_gate_count=m["two_qubit_gate_count"],
                    gate_counts_json=m["gate_counts_json"],
                    svg_relpath=svg_rel,
                    png_relpath=png_rel,
                    pdf_relpath=pdf_rel,
                    svg_sha256=svg_sha,
                    png_sha256=png_sha,
                    pdf_sha256=pdf_sha,
                )
            )

    manifest = {
        "schema_version": "1.0.0",
        "checkpoint": "CP-17.1",
        "generated_utc": timestamp_utc,
        "atlas_pdf_relpath": atlas_pdf_path.relative_to(reports_dir).as_posix(),
        "atlas_pdf_sha256": compute_file_sha256(atlas_pdf_path),
        "total_diagrams": len(records),
        "counts_by_category": {
            cat: sum(1 for r in records if r.category == cat)
            for cat in dict.fromkeys(r.category for r in records)
        },
        "cp16a_compiled_template_note": (
            "CP-16A transpiled all 270 circuit evaluations onto the identical audited CP-10.3 "
            "ibm_fez physical layout [140, 141, 142, 143, 144, 145, 136, 123, 124, 122] "
            "with opt_level=1 and seed=42, preserving the compiled gate topologies shown in "
            "HW-01..HW-09 while rescaling rotation angles per instance by 1/R_C."
        ),
        "diagrams": [asdict(r) for r in records],
    }
    return manifest
