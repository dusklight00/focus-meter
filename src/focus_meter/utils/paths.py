"""CWD-independent path resolution for models, configs, and test fixtures."""

from __future__ import annotations

import os
from pathlib import Path


def get_project_root() -> Path:
    """Return the repository root, honoring FOCUS_METER_ROOT if set."""
    env_root = os.environ.get("FOCUS_METER_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    # src/focus_meter/utils/paths.py -> parents[3] is the repo root.
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "pyproject.toml").exists():
        return candidate
    return Path.cwd()


def resolve_project_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root unless it is already absolute."""
    path = Path(relative_or_abs).expanduser()
    if path.is_absolute():
        return path
    return get_project_root() / path
