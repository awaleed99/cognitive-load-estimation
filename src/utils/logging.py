"""Structured logging and local/optional-W&B experiment tracking."""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


def get_logger(name: str, log_file: Optional[Path | str] = None, level: int = logging.INFO) -> logging.Logger:
    """Create or return a configured logger with console and optional file output."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


class ExperimentTracker:
    """Local JSONL experiment tracker with optional Weights & Biases sync."""

    def __init__(
        self,
        run_name: str,
        config: Dict[str, Any],
        log_dir: str | Path = "results/logs",
        use_wandb: bool = False,
        wandb_project: str = "cognitive-load-pack8",
        experiment_id: Optional[str] = None,
    ) -> None:
        self.run_name = run_name
        self.experiment_id = experiment_id or f"EXP-{int(time.time())}"
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.run_file = self.log_dir / f"{self.experiment_id}_{run_name}.json"
        self.records: list[Dict[str, Any]] = []
        self.summary: Dict[str, Any] = {}
        self.config = config
        self.started_at = datetime.now(timezone.utc).isoformat()
        self._wandb_run = None

        if use_wandb and os.environ.get("WANDB_API_KEY"):
            try:
                import wandb  # type: ignore

                self._wandb_run = wandb.init(
                    project=wandb_project,
                    name=f"{self.experiment_id}_{run_name}",
                    config=config,
                    reinit=True,
                )
            except Exception:
                self._wandb_run = None

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        entry = {"step": step, "time": datetime.now(timezone.utc).isoformat(), **metrics}
        self.records.append(entry)
        if self._wandb_run is not None:
            self._wandb_run.log(metrics, step=step)

    def set_summary(self, summary: Dict[str, Any]) -> None:
        self.summary.update(summary)
        if self._wandb_run is not None:
            for k, v in summary.items():
                self._wandb_run.summary[k] = v

    def finish(self) -> Path:
        payload = {
            "experiment_id": self.experiment_id,
            "run_name": self.run_name,
            "started_at": self.started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "config": self.config,
            "summary": self.summary,
            "history": self.records,
        }
        with open(self.run_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        if self._wandb_run is not None:
            self._wandb_run.finish()
        return self.run_file
