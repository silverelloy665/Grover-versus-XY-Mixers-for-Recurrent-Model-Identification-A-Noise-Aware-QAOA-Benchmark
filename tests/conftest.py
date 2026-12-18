"""Pytest session configuration.

Sets ``KMP_DUPLICATE_LIB_OK=TRUE`` (if unset) and preloads ``qiskit_aer``
when available before ``scipy``/``qiskit.transpile`` plugins initialize so
Windows OpenMP/C++ DLL initialization does not fail inside
``controller_wrappers``. If ``qiskit_aer`` is absent or broken, collection
proceeds so ``tests/test_environment.py`` reports the failure directly.
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

try:
    import qiskit_aer  # noqa: F401
except ImportError:
    pass
