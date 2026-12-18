"""Pytest session configuration.

Preloads ``qiskit_aer`` before ``scipy``/``qiskit.transpile`` plugins initialize
so Windows C++ DLL initialization order does not trigger a transient
``controller_wrappers`` load failure when ``test_environment.py`` runs later.
"""

from __future__ import annotations

import qiskit_aer  # noqa: F401
