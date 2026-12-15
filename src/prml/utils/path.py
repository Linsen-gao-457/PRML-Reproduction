"""Absolute paths to the repository root and configs."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = PROJECT_ROOT / "configs"
