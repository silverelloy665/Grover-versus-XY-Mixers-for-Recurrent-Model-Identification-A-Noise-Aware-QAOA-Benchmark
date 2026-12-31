"""CP-21 offline manuscript figure, DOCX, and audit helpers.

Strictly offline: executes zero Aer, Statevector, COBYLA, or IBM Runtime calls.
Generates the three manuscript-specific figures (encoding/mixer architectures,
nested Plan A/Plan B design, and circuit complexity vs CP-12.1 isolated noise
ablation), exports exact Plan A and Plan B paired group-level differences from
frozen results, verifies claim-to-evidence and bibliography manifests, and
renders the authoritative Markdown manuscript to DOCX via ``python-docx``.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.shared import Inches, Pt

from qaoa_model_selection.circuits.qaoa import build_qaoa_circuit
from qaoa_model_selection.encodings import (
    BinaryGroverEncoding,
    DomainWallEncoding,
    OneHotEncoding,
)
from qaoa_model_selection.optimisation.qaoa_optimizer import (
    compute_cost_normalization,
    mixer_spectral_width,
    normalized_to_circuit_angles,
)

CP21_DIR_REL = "docs/cp21_manuscript"
CP21_FIGURES_DIR_REL = "docs/cp21_manuscript/figures"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def extract_group_paired_differences(repo_root: Path) -> dict[str, Any]:
    """Reconstruct exact per-group paired H2 differences for Plan A (n=5) and Plan B (n=10)."""
    cp16b_h2 = json.loads(
        (repo_root / "results/cp16b_plan_a_held_out_inference/cp16b_h2_primary_comparisons.json").read_text(
            encoding="utf-8"
        )
    )
    plan_a_diffs: list[dict[str, Any]] = []
    for comp in cp16b_h2["comparisons"]:
        for gobs in comp["group_observations"]:
            plan_a_diffs.append(
                {
                    "plan": "Plan A",
                    "comparison_id": comp["comparison_id"],
                    "depth_p": int(comp["depth_p"]),
                    "encoding_a": comp["encoding_a"],
                    "encoding_b": comp["encoding_b"],
                    "sequence_group": gobs["sequence_group"],
                    "mean_a": float(gobs["mean_a"]),
                    "mean_b": float(gobs["mean_b"]),
                    "paired_diff": float(gobs["paired_diff"]),
                }
            )

    with (repo_root / "results/cp19_plan_b_held_out_inference/cp19_held_out_group_metrics.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        p19_rows = list(csv.DictReader(f))

    by_g_e_p: dict[tuple[str, str, int], float] = {
        (r["sequence_group"], r["encoding_name"], int(r["depth_p"])): float(r["feasible_probability"])
        for r in p19_rows
    }
    groups_b = sorted({r["sequence_group"] for r in p19_rows})
    cp19_h2 = json.loads(
        (repo_root / "results/cp19_plan_b_held_out_inference/cp19_h2_primary_comparisons.json").read_text(
            encoding="utf-8"
        )
    )
    plan_b_diffs: list[dict[str, Any]] = []
    for comp in cp19_h2["comparisons"]:
        dp = int(comp["depth_p"])
        ea = comp["encoding_a"]
        eb = comp["encoding_b"]
        diffs_chk: list[float] = []
        for g in groups_b:
            va = by_g_e_p[(g, ea, dp)]
            vb = by_g_e_p[(g, eb, dp)]
            dval = va - vb
            diffs_chk.append(dval)
            plan_b_diffs.append(
                {
                    "plan": "Plan B",
                    "comparison_id": comp["comparison_id"],
                    "depth_p": dp,
                    "encoding_a": ea,
                    "encoding_b": eb,
                    "sequence_group": g,
                    "mean_a": va,
                    "mean_b": vb,
                    "paired_diff": dval,
                }
            )
        if abs(float(np.mean(diffs_chk)) - float(comp["mean_paired_group_diff"])) > 1e-13:
            raise AssertionError(f"Plan B diff mismatch for {comp['comparison_id']}")

    return {
        "plan_a_n_groups": 5,
        "plan_a_paired_diffs": plan_a_diffs,
        "plan_b_n_groups": 10,
        "plan_b_paired_diffs": plan_b_diffs,
    }


def generate_cp21_figures(repo_root: Path) -> dict[str, str]:
    """Generate the three new manuscript figures under docs/cp21_manuscript/figures/."""
    fig_dir = repo_root / CP21_FIGURES_DIR_REL
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen inputs directly
    strata = json.loads(
        (repo_root / "results/cp20_scientific_synthesis/cp20_integrated_results_matrix.json").read_text(
            encoding="utf-8"
        )
    )["strata_comparison"]
    cp12_1 = json.loads(
        (repo_root / "results/cp12_1_thermal_isolation_audit.json").read_text(encoding="utf-8")
    )["corrected_ablation_deltas_vs_baseline"]
    cp19_corr = json.loads(
        (repo_root / "results/cp19_plan_b_held_out_inference/cp19_exploratory_and_descriptive.json").read_text(
            encoding="utf-8"
        )
    )["h4_exploratory_associational"]["pearson_r_mean_cz_vs_mean_feasibility_across_9_strata"]

    # --- Figure 2: Three Encoding and Mixer Architectures ---
    fig, ax = plt.subplots(figsize=(12.2, 5.4))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    cols = [
        (
            0.02,
            "#eaf2f8",
            "#1f4e78",
            "1. One-Hot Encoding + XY Path Mixer\n(10 Logical Qubits = 5 / window)",
            "Codewords (MSB-first):\n"
            "  A:10000 B:01000 C:00100 D:00010 E:00001\n\n"
            "Initial State |psi_0>:\n"
            "  |W_5> tensor |W_5> (unitary StatePreparation)\n\n"
            "Cost Layer U_C(gamma):\n"
            "  Local P(-gamma D) + cross-window CP(+gamma gamma_s)\n\n"
            "Mixer U_M(beta) & Implementation:\n"
            "  Nearest-neighbor XXPlusYYGate(2 beta)\n"
            "  First-order even-odd product formula\n"
            "  (trotter_steps=1); Delta: 2*sqrt(3), 4*sqrt(3)\n\n"
            "Plan B Compiled Mean CZ / Depth [140..122]:\n"
            "  p=0: 130/343 | p=1: 197/443 | p=2: 284/601",
        ),
        (
            0.35,
            "#fef5e7",
            "#9c640c",
            "2. Domain-Wall Encoding + Path Mixer\n(8 Logical Qubits = 4 / window)",
            "Codewords (MSB-first):\n"
            "  A:0000  B:1000  C:1100  D:1110  E:1111\n\n"
            "Initial State |psi_0>:\n"
            "  Uniform 5-state domain-wall superposition\n\n"
            "Cost Layer U_C(gamma):\n"
            "  Telescoping P + cross-window bilinear CP\n\n"
            "Mixer U_M(beta) & Implementation:\n"
            "  Adjacent 1- and 2-controlled RX(2 beta)\n"
            "  First-order even-odd product formula\n"
            "  (trotter_steps=1); Delta: 2*sqrt(3), 4*sqrt(3)\n\n"
            "Plan B Compiled Mean CZ / Depth [140..122]:\n"
            "  p=0: 55/161  | p=1: 120/236 | p=2: 337/719",
        ),
        (
            0.68,
            "#e8f8f5",
            "#145a32",
            "3. Binary Encoding + Rank-One Projector\n(6 Logical Qubits = 3 / window)",
            "Codewords (MSB-first; invalid {101,110,111}):\n"
            "  A:000   B:001   C:010   D:011   E:100\n\n"
            "Initial State |psi_0>:\n"
            "  |s_5> tensor |s_5> = (U|000>) tensor (U|000>)\n\n"
            "Cost Layer U_C(gamma):\n"
            "  P + CP polynomial + 64-pair XOR MCPhase\n\n"
            "Mixer U_M(beta) & Method (NOT Grover Search):\n"
            "  U exp(-i beta |000><000|) U^dagger / window\n"
            "  Exact rank-one projector (zero Trotter step)\n"
            "  Spectral width Delta: local=1.0, total=2.0\n\n"
            "Plan B Compiled Mean CZ / Depth [140..122]:\n"
            "  p=0: 10/23   | p=1: 108/182 | p=2: 140*/270*",
        ),
    ]
    for x, fc, ec, title, body in cols:
        card = mpatches.FancyBboxPatch(
            (x, 0.08),
            0.30,
            0.84,
            boxstyle="round,pad=0.015",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.5,
        )
        ax.add_patch(card)
        ax.text(x + 0.15, 0.88, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color=ec)
        ax.text(x + 0.012, 0.76, body, ha="left", va="top", fontsize=7.9, color="#17202a")
    fig.text(
        0.5,
        0.02,
        "*At p=2, frozen CP-17 binary_grover policy has gamma_2=0.0 (layer-2 cost unitary skipped; CP-10 single-instance B->D policy has 208 CZ / depth 457).",
        ha="center",
        fontsize=8.0,
        style="italic",
        color="#34495e",
    )
    ax.set_title("Three Feasible-Subspace QAOA Architectures Compared on 2-Window Switching Duffing Selection (M=5, L=2)", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 1.0])
    p_fig2 = fig_dir / "fig2_encoding_mixer_architectures.png"
    fig.savefig(p_fig2, dpi=300)
    plt.close(fig)

    # --- Figure 3: Nested Plan A and Plan B Experimental Design ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    for ax in axes:
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

    # Left panel: CP-13 partition & failure location
    axes[0].add_patch(mpatches.FancyBboxPatch((0.04, 0.08), 0.92, 0.82, boxstyle="round,pad=0.02", facecolor="#f8f9f9", edgecolor="#2c3e50", lw=1.2))
    axes[0].add_patch(mpatches.FancyBboxPatch((0.08, 0.50), 0.84, 0.34, boxstyle="round,pad=0.015", facecolor="#ebf5fb", edgecolor="#2874a6", lw=1.3))
    axes[0].text(0.50, 0.81, "CP-13 Training Partition: 15 Sequence Groups (45 Instances)", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#1b4f72")
    axes[0].text(0.50, 0.72, "Plan B Training (all 15 groups, 45 inst; CP-17: 270 probs, 2,160 restarts)\n"
                             "  Includes anchor B->D and both classical failure groups D->E, E->D\n"
                             "  Plan A Training Subset (5 groups, 15 inst; CP-15): A->A, D->B, D->E, E->A, E->D", ha="center", va="top", fontsize=8.0, color="#17202a")
    axes[0].add_patch(mpatches.FancyBboxPatch((0.12, 0.52), 0.76, 0.09, boxstyle="round,pad=0.01", facecolor="#fadbd8", edgecolor="#922b21", lw=1.1))
    axes[0].text(0.50, 0.565, "All 6 CP-13 classical DP errors occur on D->E and E->D (0 held-out failures)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#78281f")

    axes[0].add_patch(mpatches.FancyBboxPatch((0.08, 0.12), 0.84, 0.32, boxstyle="round,pad=0.015", facecolor="#e8f8f5", edgecolor="#1e8449", lw=1.3))
    axes[0].text(0.50, 0.41, "CP-13 Held-Out Partition: 10 Sequence Groups (30 Instances)", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#145a32")
    axes[0].text(0.50, 0.33, "Plan B Held-Out (all 10 groups, df=9; CP-18/19): adds B->A, C->B, C->D, C->E, E->B\n\n"
                             "Plan A Held-Out (5 groups, df=4; CP-16A/B.1): A->D, A->E, B->B, B->C, D->D\n"
                             "STRICTLY NESTED INSIDE PLAN B HELD-OUT", ha="center", va="top", fontsize=8.0, color="#17202a")
    axes[0].set_title("Grouped Split & Nested Subset Structure", fontsize=10.5, fontweight="bold")

    # Right panel: Experimental pipeline & non-pooling rule
    axes[1].add_patch(mpatches.FancyBboxPatch((0.04, 0.08), 0.92, 0.82, boxstyle="round,pad=0.02", facecolor="#f8f9f9", edgecolor="#2c3e50", lw=1.2))
    steps_txt = (
        "PLAN A (Exploratory/Pilot Multi-Instance Scope):\n"
        "  • Level A (CP-15): Ideal COBYLA on 5 train groups -> 6 frozen policies\n"
        "  • Level B (CP-16A): Frozen CP-10.3 Aer noise, 270 ckts x 5 seeds\n"
        "  • Inference (CP-16B/B.1): Paired t (df=4) + 6-test Holm + Boot B=2,000\n\n"
        "PLAN B (Expanded Multi-Instance Benchmark Scope):\n"
        "  • Level A (CP-17): Ideal COBYLA on 15 train groups -> 6 frozen policies\n"
        "  • Level B (CP-18/18.1): Frozen CP-10.3 Aer noise, 675 ckts x 10 seeds\n"
        "  • Inference (CP-19): Paired t (df=9) + 6-test Holm + Boot B=2,000\n\n"
        "SEPARATION OF INFERENCE & HARDWARE:\n"
        "  • Zero held-out leakage into policy selection (H6 train-only).\n"
        "  • Plan A (n=5) and Plan B (n=10) are NEVER pooled as n=15.\n"
        "  • Physical ibm_fez QPU (CP-10, 2,048 shots) covers B->D pilot ONLY."
    )
    axes[1].text(0.08, 0.84, steps_txt, ha="left", va="top", fontsize=8.3, color="#17202a")
    axes[1].set_title("Protocol Separation & Inference Controls", fontsize=10.5, fontweight="bold")
    fig.suptitle("Experimental Design: Plan A vs. Plan B Nested Splits and Frozen-Policy Controls", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    p_fig3 = fig_dir / "fig3_nested_plan_a_plan_b_design.png"
    fig.savefig(p_fig3, dpi=300)
    plt.close(fig)

    # --- Figure 7: Circuit Complexity vs Feasibility (Plan B) & CP-12.1 Isolated Ablations ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1))
    colors = {"one_hot": "#24557a", "domain_wall": "#b9770e", "binary_grover": "#1e7a52"}
    labels = {"one_hot": "One-hot XY (10Q)", "domain_wall": "Domain-wall (8Q)", "binary_grover": "Binary Grover-style (6Q)"}
    markers = {0: "s", 1: "^", 2: "o"}

    for r in strata:
        enc = r["encoding_name"]
        dp = int(r["depth_p"])
        cz = float(r["plan_b_mean_cz"])
        pf = float(r["plan_b_feasible_prob"])
        axes[0].scatter(cz, pf, color=colors[enc], marker=markers[dp], s=75, zorder=3)
        dx, dy = (8, 0.014) if not (enc == "domain_wall" and dp == 2) else (-62, 0.022)
        if enc == "one_hot" and dp == 2:
            dx, dy = (-52, 0.022)
        if enc == "binary_grover" and dp == 2:
            dx, dy = (8, -0.028)
        axes[0].annotate(f"{enc.split('_')[0].upper()} p={dp}\n(CZ={int(cz)})", (cz, pf), xytext=(cz + dx, pf + dy), fontsize=7.5)

    for enc in ("one_hot", "domain_wall", "binary_grover"):
        sub = sorted([r for r in strata if r["encoding_name"] == enc], key=lambda d: int(d["depth_p"]))
        axes[0].plot([r["plan_b_mean_cz"] for r in sub], [r["plan_b_feasible_prob"] for r in sub], color=colors[enc], lw=1.4, alpha=0.7, label=labels[enc])
    axes[0].set_xlabel("Mean Physical Compiled CZ Gate Count", fontsize=9.5)
    axes[0].set_ylabel("Mean Held-Out Group Feasibility P(Feas)", fontsize=9.5)
    axes[0].set_title(f"Plan B Cross-Strata Association (Exploratory r = {cp19_corr:.4f})", fontsize=10.2, fontweight="bold")
    axes[0].set_xlim(-5, 385)
    axes[0].set_ylim(0.45, 1.03)
    axes[0].grid(alpha=0.25, linestyle="--")
    axes[0].legend(frameon=True, fontsize=8.0, loc="lower left")

    # Right panel: CP-12.1 Leave-One-Out Feasibility Gain Delta P(Feas) (B->D single-instance causal isolation)
    ckts = ["one_hot_p2", "domain_wall_p2", "binary_grover_p2", "binary_grover_p0"]
    ckt_lbls = ["One-hot p=2", "Domain-wall p=2", "Binary p=2", "Binary p=0"]
    vkeys = [("no_cz_error", "No CZ Error", "#922b21"), ("no_thermal_relaxation", "No Thermal Relax.", "#d35400"), ("no_readout_error", "No Readout Error", "#2874a6"), ("no_1q_error", "No 1Q Gate Error", "#7d3c98")]
    x = np.arange(len(ckts))
    bw = 0.19
    for idx, (vk, vlabel, vc) in enumerate(vkeys):
        vals = [float(cp12_1[c][vk]["delta_feasible_probability"]["delta"]) for c in ckts]
        bars = axes[1].bar(x + (idx - 1.5) * bw, vals, bw, color=vc, label=vlabel, alpha=0.92)
        for b, v in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2.0, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ckt_lbls, fontsize=8.8)
    axes[1].set_ylabel("Feasibility Recovery Delta P(Feas) vs. Baseline", fontsize=9.5)
    axes[1].set_ylim(0.0, 0.245)
    axes[1].set_title("CP-12.1 Isolated Noise Ablation (B->D Single Instance)", fontsize=10.2, fontweight="bold")
    axes[1].grid(alpha=0.25, axis="y", linestyle="--")
    axes[1].legend(frameon=True, fontsize=8.0, loc="upper right")

    fig.suptitle("Observational CZ-Feasibility Scaling (Plan B) vs. Controlled Channel Ablations (CP-12.1)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    p_fig7 = fig_dir / "fig7_circuit_complexity_and_noise_ablation.png"
    fig.savefig(p_fig7, dpi=300)
    plt.close(fig)

    return {
        f"{CP21_FIGURES_DIR_REL}/fig2_encoding_mixer_architectures.png": file_sha256(p_fig2),
        f"{CP21_FIGURES_DIR_REL}/fig3_nested_plan_a_plan_b_design.png": file_sha256(p_fig3),
        f"{CP21_FIGURES_DIR_REL}/fig7_circuit_complexity_and_noise_ablation.png": file_sha256(p_fig7),
    }


def render_markdown_to_docx(md_path: Path, docx_path: Path, repo_root: Path) -> str:
    """Render a clean, formatted DOCX manuscript directly from the authoritative Markdown file."""
    text = md_path.read_text(encoding="utf-8")
    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(11)

    lines = text.splitlines()
    i = 0
    in_code = False
    code_buf: list[str] = []

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code:
                p = doc.add_paragraph("\n".join(code_buf))
                p.style = doc.styles["Normal"]
                for run in p.runs:
                    run.font.name = "Consolas"
                    run.font.size = Pt(9.5)
                code_buf = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        if stripped.startswith("---"):
            i += 1
            continue

        if stripped.startswith("# "):
            doc.add_heading(stripped[2:].strip(), level=0)
        elif stripped.startswith("## "):
            doc.add_heading(stripped[3:].strip(), level=1)
        elif stripped.startswith("### "):
            doc.add_heading(stripped[4:].strip(), level=2)
        elif stripped.startswith("#### "):
            doc.add_heading(stripped[5:].strip(), level=3)
        elif stripped.startswith("![") and "](" in stripped and stripped.endswith(")"):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", stripped)
            if m:
                cap, rel_img = m.group(1), m.group(2)
                img_path = (md_path.parent / rel_img).resolve()
                if img_path.is_file():
                    doc.add_picture(str(img_path), width=Inches(6.2))
                    p_cap = doc.add_paragraph(cap)
                    if p_cap.runs:
                        p_cap.runs[0].italic = True
                        p_cap.runs[0].font.size = Pt(9.5)
        elif stripped.startswith("|") and i + 1 < len(lines) and set(lines[i + 1].strip()) <= {"|", "-", ":", " "}:
            tbl_lines: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row_raw = lines[i].strip()
                cells = [c.strip() for c in row_raw.strip("|").split("|")]
                tbl_lines.append(cells)
                i += 1
            if len(tbl_lines) >= 2:
                headers = tbl_lines[0]
                body = tbl_lines[2:]
                table = doc.add_table(rows=1 + len(body), cols=len(headers))
                table.style = "Table Grid"
                for c_idx, h_txt in enumerate(headers):
                    cell = table.rows[0].cells[c_idx]
                    cell.text = h_txt
                    if cell.paragraphs and cell.paragraphs[0].runs:
                        cell.paragraphs[0].runs[0].bold = True
                        cell.paragraphs[0].runs[0].font.size = Pt(9)
                for r_idx, row_vals in enumerate(body, start=1):
                    for c_idx in range(min(len(headers), len(row_vals))):
                        cell = table.rows[r_idx].cells[c_idx]
                        cell.text = row_vals[c_idx]
                        if cell.paragraphs and cell.paragraphs[0].runs:
                            cell.paragraphs[0].runs[0].font.size = Pt(8.5)
            continue
        elif stripped.startswith("- ") or stripped.startswith("* "):
            doc.add_paragraph(stripped[2:].strip(), style="List Bullet")
        elif stripped:
            clean = stripped.replace("**", "").replace("`", "")
            doc.add_paragraph(clean)
        i += 1

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(docx_path)
    return file_sha256(docx_path)


def extract_frozen_policy_activity_table(repo_root: Path) -> dict[str, Any]:
    """Compute exact normalized/physical angles and per-layer gate activity for all 12 frozen policies."""
    m13 = json.loads((repo_root / "data/multi_instance_cp13/manifest.json").read_text(encoding="utf-8"))
    npz = np.load(repo_root / "data/multi_instance_cp13/dataset_arrays.npz")
    raw_costs = npz["raw_costs"]
    bd_idx = next(idx for idx, item in enumerate(m13["instances"]) if item["instance_id"] == "cp13_B_D_r0")
    bd_rc = float(compute_cost_normalization(raw_costs[bd_idx], 0.05).cost_range)

    encs = {
        "one_hot": OneHotEncoding(),
        "domain_wall": DomainWallEncoding(),
        "binary_grover": BinaryGroverEncoding(),
    }
    rows: list[dict[str, Any]] = []
    for plan_name, rel_path in (
        ("Plan A (CP-15)", "results/cp15_plan_a_level_a/cp15_selected_shared_policies.json"),
        ("Plan B (CP-17)", "results/cp17_plan_b_level_a/cp17_selected_shared_policies.json"),
    ):
        pol_data = json.loads((repo_root / rel_path).read_text(encoding="utf-8"))
        for p in pol_data["selected_policies"]:
            ek = str(p["encoding_name"])
            dp = int(p["depth_p"])
            g_norm = [float(v) for v in p["selected_normalized_gammas"]]
            b_norm = [float(v) for v in p["selected_normalized_betas"]]
            loc_w, tot_w = mixer_spectral_width(encs[ek], num_windows=2)
            g_phys, b_phys = normalized_to_circuit_angles(g_norm, b_norm, bd_rc, tot_w)
            art = build_qaoa_circuit(encs[ek], raw_costs[bd_idx], 0.05, g_phys, b_phys, trotter_steps=1)
            layer_gates = [
                {"layer": idx + 1, "cost_gates": la[0].circuit.size(), "mixer_gates": la[1].circuit.size()}
                for idx, la in enumerate(art.layer_artifacts)
            ]
            active_cost = sum(1 for gp in g_phys if abs(gp) > 1e-12)
            active_mixer = sum(1 for bp in b_phys if abs(bp) > 1e-12)
            if dp == 1 and active_mixer == 0:
                interp = (
                    "p=1 mixer collapses (beta~0 -> U_M(beta)~I); cost layer U_C(gamma_1) stays physically active "
                    "(emitted gates add hardware/Aer noise) but commutes with Z measurement so ideal P(x)=1/25."
                )
            elif dp == 2 and active_cost == 1 and active_mixer == 2 and ek == "binary_grover":
                interp = (
                    "Layer-2 cost angle gamma_2=0.0 exactly (U_C(0)=I skipped, 0 gates); both exact rank-one "
                    "mixers commute and compose unitarily to U_M(beta_1+beta_2) U_C(gamma_1), giving effective "
                    "unitary depth p_eff=1 while executing 2 mixer blocks physically (140 CZ vs 208 CZ when gamma_2!=0)."
                )
            else:
                interp = f"Fully parameterized p_eff={dp} circuit ({active_cost} active cost, {active_mixer} active mixer layers)."

            rows.append(
                {
                    "plan": plan_name,
                    "encoding_name": ek,
                    "nominal_depth_p": dp,
                    "candidate_id": str(p["candidate_id"]),
                    "normalized_gammas": g_norm,
                    "normalized_betas": b_norm,
                    "anchor_bd_cost_range_rc": bd_rc,
                    "mixer_total_width": float(tot_w),
                    "anchor_bd_physical_gammas": [float(v) for v in g_phys],
                    "anchor_bd_physical_betas": [float(v) for v in b_phys],
                    "layer_gate_counts": layer_gates,
                    "active_cost_layers": active_cost,
                    "active_mixer_layers": active_mixer,
                    "effective_unitary_cost_layers": active_cost,
                    "interpretation": interp,
                }
            )
    return {"anchor_instance": "cp13_B_D_r0", "anchor_rc": bd_rc, "policies": rows}


def audit_cp21_manuscript_deliverables(repo_root: Path) -> dict[str, Any]:
    """Run offline numerical, reference, terminology, and claim-to-evidence checks on CP-21 outputs."""
    cp21_dir = repo_root / CP21_DIR_REL
    paired_diffs = extract_group_paired_differences(repo_root)
    policy_table = extract_frozen_policy_activity_table(repo_root)

    # Check claims matrix
    claims_path = cp21_dir / "cp21_claim_to_evidence_matrix.json"
    claims_data = json.loads(claims_path.read_text(encoding="utf-8"))
    claims = claims_data["claims"]
    missing_sources: list[str] = []
    unresolved_unsupported: list[str] = []
    status_counts: dict[str, int] = {}
    for c in claims:
        status = c["verification_status"]
        status_counts[status] = status_counts.get(status, 0) + 1
        src_rel = c["evidence_source"]
        if not (repo_root / src_rel).exists():
            missing_sources.append(f"{c['claim_id']}:{src_rel}")
        if status == "unsupported":
            unresolved_unsupported.append(c["claim_id"])

    # Check references & bib consistency (incl. Choi 2026 QST & Xie 2025 PRA)
    ref_ver = json.loads((cp21_dir / "cp21_reference_verification.json").read_text(encoding="utf-8"))
    bib_text = (cp21_dir / "cp21_references.bib").read_text(encoding="utf-8")
    verified_keys = [r["bib_key"] for r in ref_ver["references"] if r["verification_status"] == "verified"]
    unverified_keys = [r["bib_key"] for r in ref_ver["references"] if r["verification_status"] != "verified"]
    all_verified_in_bib = all(f"{{{k}," in bib_text for k in verified_keys)
    no_unverified_in_bib = all(f"{{{k}," not in bib_text for k in unverified_keys)
    xie_pra_verified = "10.1103/PhysRevA.111.012401" in bib_text and "Xie2025GroverBound" in bib_text
    choi_qst_verified = "10.1088/2058-9565/aebe5e" in bib_text and "2606.11530" in bib_text

    # Terminology checks across authored CP-21 markdown deliverables
    zero_shot_hits: dict[str, int] = {}
    for md_name in (
        "cp21_full_manuscript.md",
        "cp21_supplementary_material.md",
        "cp21_novelty_and_literature_review.md",
        "cp21_independent_reviewer_assessment.md",
    ):
        md_txt = (cp21_dir / md_name).read_text(encoding="utf-8")
        # Allow explaining why we avoided/replaced "zero-shot" only in reviewer notes if clearly quoted,
        # but check exact phrase count cleanly.
        cnt = len(re.findall(r"zero-shot", md_txt, flags=re.IGNORECASE))
        if cnt > 0:
            zero_shot_hits[md_name] = cnt

    # Enforce zero occurrences of "zero-shot" in main manuscript and supplementary material
    ms_clean_zero_shot = zero_shot_hits.get("cp21_full_manuscript.md", 0) == 0 and zero_shot_hits.get("cp21_supplementary_material.md", 0) == 0

    # AST strictly offline check on CP-21 tools/experiment scripts
    forbidden_roots = {"qiskit_aer", "qiskit_ibm_runtime"}
    offline_clean = True
    for rel in (
        "src/qaoa_model_selection/simulation/cp21_manuscript_tools.py",
        "experiments/cp21_generate_manuscript_artifacts.py",
    ):
        tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(a.name.split(".")[0] in forbidden_roots or a.name.startswith("scipy.optimize") for a in node.names):
                    offline_clean = False
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in forbidden_roots or node.module.startswith("scipy.optimize"):
                    offline_clean = False

    required_files = [
        "cp21_full_manuscript.md",
        "cp21_full_manuscript.docx",
        "cp21_supplementary_material.md",
        "cp21_independent_reviewer_assessment.md",
        "cp21_novelty_and_literature_review.md",
        "cp21_claim_to_evidence_matrix.json",
        "cp21_references.bib",
        "cp21_reference_verification.json",
        "cp21_policy_activity_table.json",
        "README.md",
        "figures/fig2_encoding_mixer_architectures.png",
        "figures/fig3_nested_plan_a_plan_b_design.png",
        "figures/fig7_circuit_complexity_and_noise_ablation.png",
    ]
    files_present = {fn: (cp21_dir / fn).is_file() for fn in required_files}

    all_passed = (
        all(files_present.values())
        and not missing_sources
        and not unresolved_unsupported
        and all_verified_in_bib
        and no_unverified_in_bib
        and xie_pra_verified
        and choi_qst_verified
        and ms_clean_zero_shot
        and offline_clean
        and len(paired_diffs["plan_a_paired_diffs"]) == 30
        and len(paired_diffs["plan_b_paired_diffs"]) == 60
        and len(policy_table["policies"]) == 12
    )

    return {
        "schema_version": "1.0.0",
        "all_passed": all_passed,
        "files_present": files_present,
        "claims_summary": {
            "total_claims": len(claims),
            "status_counts": status_counts,
            "missing_evidence_sources": missing_sources,
            "unresolved_unsupported_claims": unresolved_unsupported,
        },
        "references_summary": {
            "total_records": len(ref_ver["references"]),
            "verified_count": len(verified_keys),
            "unverified_count": len(unverified_keys),
            "all_verified_in_bib": all_verified_in_bib,
            "no_unverified_in_bib": no_unverified_in_bib,
            "xie_2025_pra_verified": xie_pra_verified,
            "choi_2026_qst_verified": choi_qst_verified,
        },
        "terminology_summary": {
            "zero_shot_counts": zero_shot_hits,
            "manuscript_and_supp_zero_shot_free": ms_clean_zero_shot,
        },
        "policy_activity_rows": len(policy_table["policies"]),
        "paired_differences_counts": {
            "plan_a_rows": len(paired_diffs["plan_a_paired_diffs"]),
            "plan_b_rows": len(paired_diffs["plan_b_paired_diffs"]),
        },
        "offline_ast_purity": offline_clean,
        "pdf_rendered": False,
        "pdf_disclosure": "PDF rendering skipped because no reliable LaTeX/Pandoc PDF toolchain is relied upon without modifying project dependencies; authoritative Markdown and DOCX are provided.",
    }
