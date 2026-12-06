"""
src/utils/logging_utils.py
==========================
Experiment logging utilities that support Weights & Biases (wandb) with a
CSV fallback when wandb is unavailable or raises an error on initialisation.

Public API
----------
ExperimentLogger  – Class wrapping wandb / CSV logging.
log_to_csv        – Standalone helper: append a row dict to a CSV file.
"""

from __future__ import annotations

import csv
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Dict, Optional, Union


def sha256_file(file_path: Union[str, Path], chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file on disk using streaming chunks."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def extract_hf_snapshot_commit(cached_path: Union[str, Path]) -> Optional[str]:
    """Extract the immutable Hugging Face commit SHA from a cached snapshot file path."""
    p = Path(cached_path).resolve()
    parts = p.parts
    if "snapshots" in parts:
        idx = parts.index("snapshots")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return None


# ---------------------------------------------------------------------------
# Standalone CSV helper
# ---------------------------------------------------------------------------


def log_to_csv(csv_path: str, row_dict: Dict) -> None:
    """Append a row to a CSV file, creating the file with a header if needed.

    Parameters
    ----------
    csv_path:
        Destination file path.  Parent directories are created automatically.
    row_dict:
        Mapping of column names → values for this row.
    """
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = path.exists() and path.stat().st_size > 0
    fieldnames = list(row_dict.keys())

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


# ---------------------------------------------------------------------------
# ExperimentLogger
# ---------------------------------------------------------------------------


class ExperimentLogger:
    """Unified experiment logger with wandb / CSV fallback.

    On construction the logger attempts to initialise a wandb run.  If wandb
    is not installed, or if ``wandb.init`` raises any exception, logging falls
    back to appending rows to a CSV file (if ``csv_path`` is provided).

    Parameters
    ----------
    project_name:
        wandb project name.
    run_name:
        wandb run name (also used as a human-readable label in CSV logs).
    config_dict:
        Hyperparameter / config dictionary logged to wandb or used as the CSV
        header.
    use_wandb:
        Whether to *attempt* a wandb run.  Set ``False`` to skip wandb and go
        straight to CSV.  Default: ``True``.
    csv_path:
        Path to the fallback / supplementary CSV log file.  If ``None`` and
        wandb also fails, metrics are silently discarded.
    """

    def __init__(
        self,
        project_name: str,
        run_name: str,
        config_dict: Dict,
        use_wandb: bool = True,
        csv_path: Optional[str] = None,
    ) -> None:
        self.project_name = project_name
        self.run_name = run_name
        self.config_dict = config_dict
        self.csv_path = csv_path
        self._wandb = None  # holds the wandb module when active

        if use_wandb:
            try:
                import wandb  # type: ignore

                wandb.init(
                    project=project_name,
                    name=run_name,
                    config=config_dict,
                )
                self.use_wandb = True
                self._wandb = wandb
            except ImportError:
                print(
                    "[ExperimentLogger] wandb not installed — falling back to CSV."
                )
                self.use_wandb = False
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[ExperimentLogger] wandb.init failed ({exc!r}) "
                    "— falling back to CSV."
                )
                self.use_wandb = False
        else:
            self.use_wandb = False

        # Ensure destination directory exists for lazy metric-driven CSV header creation
        if self.csv_path:
            Path(self.csv_path).parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def log(self, metrics_dict: Dict, step: Optional[int] = None) -> None:
        """Log a dictionary of metrics.

        Parameters
        ----------
        metrics_dict:
            Key-value pairs to log (e.g. ``{"loss": 0.42, "iou": 0.75}``).
        step:
            Global step / epoch index.  Passed to ``wandb.log`` if provided.
        """
        if self.use_wandb and self._wandb is not None:
            kwargs = {"step": step} if step is not None else {}
            self._wandb.log(metrics_dict, **kwargs)
        elif self.csv_path:
            row = {"run_name": self.run_name, "step": step}
            row.update(metrics_dict)
            log_to_csv(self.csv_path, row)

    # ------------------------------------------------------------------
    def log_commit_hash(self) -> None:
        """Log the current git commit hash as a ``commit_hash`` metric.

        Runs ``git rev-parse HEAD`` via subprocess.  Silently skips if git is
        not available or the working directory is not a git repository.
        """
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                commit_hash = result.stdout.strip()
                self.log({"commit_hash": commit_hash})
            else:
                print(
                    f"[ExperimentLogger] git rev-parse failed: {result.stderr.strip()}"
                )
        except FileNotFoundError:
            print("[ExperimentLogger] git not found — skipping commit hash logging.")
        except subprocess.TimeoutExpired:
            print("[ExperimentLogger] git rev-parse timed out.")

    # ------------------------------------------------------------------
    def finish(self) -> None:
        """Finalise the wandb run (no-op when using CSV fallback)."""
        if self.use_wandb and self._wandb is not None:
            try:
                self._wandb.finish()
            except Exception:  # noqa: BLE001
                pass
