"""Provenance verification and SHA-256 artifact inventory for CP-00 through CP-17."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any

# Canonical chronological checkpoint ledger verified from git history.
EXPECTED_CHECKPOINT_COMMITS: tuple[dict[str, str], ...] = (
    {"checkpoint": "CP-00", "commit": "cf21ccd3a04ccb6053d00316d063f6389533f51e", "subject": "chore: initialize quantum research project"},
    {"checkpoint": "CP-01", "commit": "4bd32b9951cfa114027684cacb3e7cbd97b9cb54", "subject": "feat: implement switching Duffing simulator and weak-form modelling"},
    {"checkpoint": "CP-02", "commit": "f95c929cfc2403f7357eefb3b17c597dbf0d53b8", "subject": "feat: implement exact classical model-selection solver"},
    {"checkpoint": "CP-03", "commit": "f0114533c80ba5413575e1d8f1ab20fd46fe631b", "subject": "feat: implement and verify quantum state encodings and preparation"},
    {"checkpoint": "CP-04", "commit": "1646ca811eff4b3bc99bdf722f9a82b8b50a0080", "subject": "feat: implement and verify QAOA cost layers and switching oracles"},
    {"checkpoint": "CP-05", "commit": "18924b340f850b7faef066835653883d4e2c8918", "subject": "feat: implement and verify constraint-preserving QAOA mixers"},
    {"checkpoint": "CP-05.1", "commit": "92e882085a5359ff377c0d110bce5fa0018e7c1c", "subject": "fix: remove unsafe OpenMP test workaround"},
    {"checkpoint": "CP-06", "commit": "6fc84be21950cb5d86ae7690589dc8320f38d106", "subject": "feat: integrate QAOA circuits and verify ideal statevector evolution"},
    {"checkpoint": "CP-07", "commit": "44dbfa508c9dee5bed2a09ccd92a69d87a3cd06d", "subject": "feat: integrate QAOA circuits and verify ideal statevector evolution"},
    {"checkpoint": "CP-08", "commit": "4155a53182e746b551868cea9c7dae8c959e01d2", "subject": "feat: add IBM backend calibration and noise model infrastructure"},
    {"checkpoint": "CP-09", "commit": "c1702780f675266b4dbecea4d6c6dd9983d70fe3", "subject": "feat: benchmark noisy QAOA across encodings using frozen IBM calibration"},
    {"checkpoint": "CP-10", "commit": "c8b7bf9a20ebdcf025e5c4142e49c97121925a5d", "subject": "feat: validate QAOA encodings on IBM quantum hardware"},
    {"checkpoint": "CP-11", "commit": "dcff25ae63ab56c85a81c94229926e515c8c4340", "subject": "feat: validate IBM hardware results against matched calibration simulation"},
    {"checkpoint": "CP-11.1", "commit": "431c6cd35b8bcd451e6441b4b36b2c856af04d5b", "subject": "fix: correct CP-11 distribution distance and uncertainty reporting"},
    {"checkpoint": "CP-11.2", "commit": "28553684bb95fe52fe61f57a435e3bb7a4640b06", "subject": "audit: clarify CP-11 statistical reporting and inference consistency"},
    {"checkpoint": "CP-12", "commit": "3a83f7c2fd088f55e5ce3f48c8bc9c863880a409", "subject": "feat: analyze QAOA sensitivity to IBM noise components"},
    {"checkpoint": "CP-12.1", "commit": "6e0b0afeea639a387c8da6182d324acb71330f8e", "subject": "fix: isolate thermal relaxation in noise ablation study"},
    {"checkpoint": "CP-12.2", "commit": "2bbe8ce1e498f616e409383ac622da11da7c4c1f", "subject": "audit: reconcile CP-12.1 statistical reporting and scientific claims"},
    {"checkpoint": "CP-13", "commit": "108a08aaec128de1a92ede7964ced7220121172b", "subject": "chore(cp13): track compressed CP-13 dataset arrays archive"},
    {"checkpoint": "CP-13.1", "commit": "b007ecabf3cc4646c245aff2700dd66df054e852", "subject": "audit: clarify CP-13 recovery metrics and held-out limitations"},
    {"checkpoint": "CP-14", "commit": "00cc74a7325730bb3c47a409dda989f3ce0b99bb", "subject": "docs: define CP-14 multi-instance benchmark protocol"},
    {"checkpoint": "CP-14.1", "commit": "47bed4306366771fc5c1ff5e98d6231b1c5ad5f2", "subject": "fix: reconcile CP-14 protocol and resource accounting"},
    {"checkpoint": "CP-14.2", "commit": "df5a4e27943c7497d8beaf3dc2a72d8d6db705e9", "subject": "fix: finalize CP-14 statistical definitions and resource budgets"},
    {"checkpoint": "CP-14.3", "commit": "a8eb86ebc24d63374a6a8e79d06b9795cbcaa3c1", "subject": "fix: account for complete H6 policy candidate scoring"},
    {"checkpoint": "CP-15", "commit": "35d051aea52c7827ad08762d51483e5e8fcd3ba1", "subject": "feat: run Plan A noiseless Statevector optimization"},
    {"checkpoint": "CP-16A", "commit": "0ae0a1615f15c8012f88ab8a787584972a3e65d6", "subject": "feat: evaluate Plan A QAOA policies under frozen Aer noise"},
    {"checkpoint": "CP-16B", "commit": "1ffc07a523d9775c2bfe4324458b459442944b1b", "subject": "feat: evaluate Plan A held-out zero-shot performance"},
    {"checkpoint": "CP-16B.1", "commit": "cbd68742a62f8aa11edf81b126bf70e9e8ed6aad", "subject": "audit: independently verify CP-16B inference and claims"},
    {"checkpoint": "CP-17", "commit": "fa1448d32f77d4b62f8b9e60423d4bda8322478e", "subject": "feat: optimize Plan B QAOA policies across training instances"},
)

PINNED_UPSTREAM_SHA256: dict[str, str] = {
    "configs/backend_snapshots/ibm_fez_calibration_20261218T061346Z.json": "a07d33ec7bed8029926eddb0d821e36b36d8ec0e5afa8cfd2b7a69dd44f781d7",
    "configs/backend_snapshots/ibm_fez_noise_manifest_20261218T061346Z.json": "90d68f100e75b660d94aa0fb8a90351d19df72094276d30faf861c205fcff1fa",
    "configs/backend_snapshots/ibm_fez_calibration_cp10_20261219T154053Z.json": "da9a385864e89352849dacf31b81b79791ec39242338b83c8a8d868063dcc36e",
    "results/cp09_noisy_qaoa.json": "dffb8c60edba040306e2d1fdce19fb6563ce1d2fbdc3951fa371a5ce1f5eea95",
    "results/cp10_compiled_circuits_20261219T154053Z_layout_cp10_3.qpy": "002d8e03e1877fa34917c434ec27cfd9f5ce91ff7d53bc1a2e2435def5dbe2ed",
    "results/cp10_qpu_preflight_20261219T154053Z_layout_cp10_3.json": "25c5378f4c681568b968be9bed3ec66785d67954bcee1b43a5816e974c53b2a9",
    "results/cp10_qpu_hardware_results.json": "ac95265c6968552d7d2c19dc6bfdc980d264a18f5d475b2d9773758f0c4e3434",
    "results/cp10_submitted_job_receipt.json": "67faf18ead2daa9486c5b140987a0a5705ff913ba12e6c219b746ffabdba6763",
    "results/cp11_matched_calibration_validation.json": "0991799d87a5e2a002321150d02d9e5159012f7ef021fa074532d181b06cc7fb",
    "results/cp11_1_statistical_audit.json": "bf4ba777d61ba6d37c04358ee3b2e0db520b943d5587edcbf94852773d5cae06",
    "results/cp11_2_reporting_consistency_audit.json": "9bd960a9e3f0b66d7bab704e982358b51bd5bff85aeaabfd30e5be57656717e0",
    "results/cp12_noise_component_ablation.json": "59ac97d38b60ad0a9cb13bc79e8fd4b72c2dffc68e3033e6713e981ddc3ffa1d",
    "results/cp12_1_thermal_isolation_audit.json": "924e05ea75dc679658a43868d1ea145f89e1f74a28bc53c8c89972841838d08d",
    "data/multi_instance_cp13/dataset_arrays.npz": "1008854d4c1c9eabbfe308763fdb18d1f3fdf6b37d11ff130ed7002a6e3c9748",
    "data/multi_instance_cp13/manifest.json": "f0ea6152e01fac855c7e271d9143cd0f8b865ee02a173ad7abfb28ec64c84670",
    "results/cp15_plan_a_level_a/cp15_selected_shared_policies.json": "fc8811fcb8bb5f9a4477d74312e8d953a2494469e6af9a03b1a22fd661cc73cd",
}


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using 1 MiB streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_git(repo_root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _is_ancestor(repo_root: Path, ancestor: str, head_ref: str = "HEAD") -> bool:
    completed = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, head_ref],
        cwd=str(repo_root),
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0


def _classify_checkpoint(relpath: str) -> str:
    """Infer primary checkpoint tag from a repository-relative path."""
    lower = relpath.lower()
    for token, tag in (
        ("cp17_1", "CP-17.1"),
        ("cp17", "CP-17"),
        ("cp16b_1", "CP-16B.1"),
        ("cp16b", "CP-16B"),
        ("cp16a", "CP-16A"),
        ("cp15", "CP-15"),
        ("cp14_3", "CP-14.3"),
        ("cp14_2", "CP-14.2"),
        ("cp14_1", "CP-14.1"),
        ("cp14", "CP-14"),
        ("cp13_1", "CP-13.1"),
        ("cp13", "CP-13"),
        ("cp12_2", "CP-12.2"),
        ("cp12_1", "CP-12.1"),
        ("cp12", "CP-12"),
        ("cp11_2", "CP-11.2"),
        ("cp11_1", "CP-11.1"),
        ("cp11", "CP-11"),
        ("cp10", "CP-10"),
        ("cp09", "CP-09"),
        ("cp08", "CP-08"),
        ("cp07", "CP-07"),
        ("cp06", "CP-06"),
        ("cp05_1", "CP-05.1"),
        ("cp05", "CP-05"),
        ("cp04", "CP-04"),
        ("cp03", "CP-03"),
        ("cp02", "CP-02"),
        ("cp01", "CP-01"),
        ("20261218t061346z", "CP-08"),
        ("20261219t", "CP-10"),
    ):
        if token in lower:
            return tag
    if lower.startswith("src/qaoa_model_selection/dynamics/"):
        return "CP-01"
    if lower.startswith("src/qaoa_model_selection/optimisation/"):
        return "CP-02/CP-07"
    if lower.startswith("src/qaoa_model_selection/encodings/"):
        return "CP-03"
    if lower.startswith("src/qaoa_model_selection/circuits/"):
        return "CP-04..CP-06"
    return "Repository"


def verify_provenance(repo_root: Path) -> dict[str, Any]:
    """Verify git history ancestry and pinned upstream SHA-256 digests."""
    repo_root = repo_root.resolve()
    branch = _run_git(repo_root, "rev-parse", "--abbrev-ref", "HEAD")
    head_commit = _run_git(repo_root, "rev-parse", "HEAD")

    commit_checks: list[dict[str, Any]] = []
    all_ancestors_ok = True
    for entry in EXPECTED_CHECKPOINT_COMMITS:
        # Handle prefix hashes cleanly if short/39-char hashes exist in legacy prompts
        full_or_prefix = entry["commit"]
        ok = _is_ancestor(repo_root, full_or_prefix, "HEAD")
        resolved = ""
        if ok:
            resolved = _run_git(repo_root, "rev-parse", full_or_prefix)
        else:
            all_ancestors_ok = False
        commit_checks.append(
            {
                "checkpoint": entry["checkpoint"],
                "expected_commit": full_or_prefix,
                "resolved_commit": resolved,
                "subject": entry["subject"],
                "is_ancestor_of_head": ok,
            }
        )

    hash_checks: list[dict[str, Any]] = []
    all_hashes_ok = True
    for relpath, expected_sha in PINNED_UPSTREAM_SHA256.items():
        fpath = repo_root / relpath
        exists = fpath.is_file()
        actual_sha = compute_file_sha256(fpath) if exists else ""
        matched = exists and (actual_sha == expected_sha)
        if not matched:
            all_hashes_ok = False
        hash_checks.append(
            {
                "relpath": relpath,
                "exists": exists,
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
                "matches": matched,
                "size_bytes": fpath.stat().st_size if exists else 0,
            }
        )

    # Verify no KMP OpenMP env-var workaround exists in pyproject/src/tests/experiments and --capture=sys intact.
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    capture_sys_ok = "--capture=sys" in pyproject_text
    kmp_var = "KMP_DUPLICATE_" + "LIB_OK"
    kmp_absent = os.environ.get(kmp_var) is None
    for sub in ("pyproject.toml", "src", "tests", "experiments"):
        target = repo_root / sub
        if target.is_file():
            if kmp_var in target.read_text(encoding="utf-8", errors="ignore"):
                kmp_absent = False
        elif target.is_dir():
            for p in target.rglob("*.py"):
                if kmp_var in p.read_text(encoding="utf-8", errors="ignore"):
                    kmp_absent = False

    return {
        "schema_version": "1.0.0",
        "checkpoint": "CP-17.1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(repo_root),
        "branch": branch,
        "head_at_verification": head_commit,
        "all_checkpoint_ancestors_verified": all_ancestors_ok,
        "all_pinned_hashes_verified": all_hashes_ok,
        "pyproject_capture_sys_present": capture_sys_ok,
        "kmp_duplicate_lib_ok_absent": kmp_absent,
        "execution_guardrails": {
            "new_qaoa_optimization_executed": False,
            "new_aer_simulations_executed": False,
            "ibm_runtime_accessed": False,
            "qpu_jobs_submitted": False,
            "fresh_calibration_retrieved": False,
        },
        "checkpoint_commits": commit_checks,
        "pinned_artifact_hashes": hash_checks,
    }


def build_artifact_inventory(repo_root: Path) -> dict[str, Any]:
    """Build a complete SHA-256 inventory of all repository source, data, config, doc, and result files."""
    repo_root = repo_root.resolve()
    roots = ("src", "experiments", "tests", "docs", "configs", "data", "results")
    tracked_raw = _run_git(repo_root, "ls-files")
    tracked_set = {line.replace("\\", "/") for line in tracked_raw.splitlines() if line.strip()}

    items: list[dict[str, Any]] = []
    for root_file in ("pyproject.toml", "requirements.txt", "README.md", ".gitignore"):
        fpath = repo_root / root_file
        if fpath.is_file():
            items.append(
                {
                    "relpath": root_file,
                    "category": "repo_root",
                    "checkpoint_tag": _classify_checkpoint(root_file),
                    "extension": fpath.suffix,
                    "size_bytes": fpath.stat().st_size,
                    "sha256": compute_file_sha256(fpath),
                    "git_tracked": root_file in tracked_set,
                }
            )

    for folder in roots:
        base = repo_root / folder
        if not base.exists():
            continue
        for fpath in sorted(p for p in base.rglob("*") if p.is_file()):
            if "__pycache__" in fpath.parts or fpath.suffix in {".pyc", ".pyo"}:
                continue
            rel = fpath.relative_to(repo_root).as_posix()
            if fpath.name == ".gitkeep":
                continue
            items.append(
                {
                    "relpath": rel,
                    "category": folder,
                    "checkpoint_tag": _classify_checkpoint(rel),
                    "extension": fpath.suffix,
                    "size_bytes": fpath.stat().st_size,
                    "sha256": compute_file_sha256(fpath),
                    "git_tracked": rel in tracked_set,
                }
            )

    by_category: dict[str, int] = {}
    for entry in items:
        by_category[entry["category"]] = by_category.get(entry["category"], 0) + 1

    return {
        "schema_version": "1.0.0",
        "checkpoint": "CP-17.1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_files_inventoried": len(items),
        "counts_by_category": by_category,
        "files": items,
    }
