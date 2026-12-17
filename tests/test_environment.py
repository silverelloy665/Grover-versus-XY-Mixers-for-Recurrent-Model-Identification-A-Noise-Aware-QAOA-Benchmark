"""Checkpoint 1 smoke tests for package structure and environment dependencies."""

import importlib
import sys

import qaoa_model_selection


def test_package_metadata() -> None:
    """Verify the project package is importable and exposes a version."""
    assert qaoa_model_selection.__version__ == "0.1.0"


def test_python_version() -> None:
    """Verify Python runtime satisfies the documented minimum version."""
    assert sys.version_info >= (3, 13)


def test_core_dependencies_importable() -> None:
    """Verify required scientific and quantum packages are installed and importable."""
    required_modules = [
        "qiskit",
        "qiskit_aer",
        "qiskit_ibm_runtime",
        "numpy",
        "scipy",
        "matplotlib",
    ]
    for module_name in required_modules:
        mod = importlib.import_module(module_name)
        assert mod is not None
