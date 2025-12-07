from __future__ import annotations

from datetime import datetime
from pathlib import Path


def create_run_dir(root: str | Path = "outputs/runs", prefix: str = "run") -> Path:
    """Create a timestamped run directory."""
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = root_path / f"{prefix}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir
