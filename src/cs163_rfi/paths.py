"""Project folders, read from the .env file at the repo root.

Copy .env.example to .env and edit it; .env is not in git. A variable already
set in the environment (for example by a Slurm script) wins over .env.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = REPO_ROOT / ".env"


def _read_env(path):
    values = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("\"'")
    return values


def _setting(key):
    value = os.environ.get(key) or _ENV.get(key)
    if not value or value == "your-name":
        raise RuntimeError(f"Set {key} in {ENV_FILE} (run `bash setup.sh` or copy .env.example).")
    return value


_ENV = _read_env(ENV_FILE)
NAME = _setting("RFI_NAME")
def _project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


DATA_DIR = _project_path(_setting("RFI_DATA_DIR"))
CHECKPOINTS_ROOT = _project_path(_setting("RFI_CHECKPOINTS_ROOT"))
CHECKPOINT_DIR = CHECKPOINTS_ROOT / NAME  # your .pt files; mirrors the layout of results/
RESULTS_DIR = REPO_ROOT / "results"  # generated local metrics and plots; ignored by Git


def _optional_path(key):
    value = os.environ.get(key) or _ENV.get(key)
    return _project_path(value) if value else None


UNLABELLED_DIR = _optional_path("RFI_UNLABELLED_DIR")
ANNOTATIONS_DIR = _optional_path("RFI_ANNOTATIONS_DIR")
ANNOTATIONS_BACKUP_DIR = _optional_path("RFI_ANNOTATIONS_BACKUP_DIR")

INJECTION_DATA_DIR = _optional_path("RFI_INJECTION_DATA_DIR")
REAL_BACKGROUNDS_DIR = _optional_path("RFI_REAL_BACKGROUNDS_DIR")
INJECTION_DEMO_DIR = _optional_path("RFI_INJECTION_DEMO_DIR")
WEAK_DATA_DIR = _optional_path("RFI_WEAK_DATA_DIR")

# Global CNN failure analysis (cs163_rfi.failure_*): the supplied v2 kit and the full-96 injection export.
KIT_DIR = _optional_path("RFI_KIT_DIR")
FULL96_INJECTION_DIR = _optional_path("RFI_FULL96_INJECTION_DIR")
