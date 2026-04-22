"""Pytest configuration for local package imports and temporary directories."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

TMP_ROOT = Path(__file__).resolve().parents[1] / ".tmp_pytest"
TMP_ROOT.mkdir(parents=True, exist_ok=True)


@pytest.fixture
def tmp_path(request: pytest.FixtureRequest) -> Path:
    """Provide a writable temporary directory inside the repository workspace."""

    candidate = TMP_ROOT / request.node.name
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate
