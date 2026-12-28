"""Configuration and preflight for an existing, trusted Linux lab workspace."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from ..evaluation.catalog import RECORDS, TASKS, digest, require

BANKS = dict(zip(TASKS, ("act_g", "act_b", "act_a", "act_a")))
LAYOUTS = ("original", "clear", "fixed", "heavy", "retained", "level", "drift", "drift_neg")
STRATEGIES = ("auto", "direct", "direct_slide", "detour", "joint", "economy")
LATERAL = ("wrist", "depth", "constant", "agreement")


@dataclass(frozen=True)
class Settings:
    """Paths supplied by the caller and the approved simulation-only configuration."""

    workspace: Path
    task: str
    layout: str = "original"
    strategy: str = "auto"
    lateral: str = "wrist"
    gpu: int | None = None
    name: str | None = None

    def __post_init__(self):
        require(self.task in BANKS, "Unsupported benchmark task")
        require(self.layout in LAYOUTS and self.strategy in STRATEGIES, "Unsupported layout or strategy")
        require(self.lateral in LATERAL, "Unsupported wrist rule")
        require(self.workspace.is_absolute(), "Supply an absolute path to the local asset workspace")
        if self.name is not None:
            require(re.fullmatch("[a-z0-9][a-z0-9_-]{0,62}", self.name), "Use a new lowercase run ID")
            require(self.gpu is not None and 0 <= self.gpu <= 7, "An explicit GPU index is required for execution")

    @property
    def bank(self) -> str:
        return BANKS[self.task]

    @property
    def runtime(self) -> Path:
        return self.workspace / "inputs" / self.task / "runtime"

    @property
    def output(self) -> Path:
        require(self.name, "No output folder is allocated for a check")
        return self.workspace / "work" / "modular" / str(self.name)

    def verify(self) -> int:
        """Check the task, motion and layer digests without starting Kit or creating files."""
        root = self.workspace
        require(root.is_dir() and root.resolve() == root, "Use the resolved data-volume root")
        spec = json.loads((RECORDS / "inputs.json").read_text(encoding="utf-8"))
        identifiers = (
            f"{self.bank}/{self.task}/",
            f"inputs/{self.task}/",
            f"assets/seams03/{self.task[:3]}.",
            f"perception/raw03/raw_{self.task[:3]}/",
            "assets/act_home.json",
            "assets/forest.npz",
        )
        selected = {k: v for k, v in spec.items() if k.startswith(identifiers)}
        require(len(selected) == 13, "Incomplete asset manifest")
        for key, expected in selected.items():
            path = root / key
            require(path.resolve().is_relative_to(root) and path.is_file(), f"Missing workspace input {key}")
            require(
                path.stat().st_size == expected["bytes"] and digest(path) == expected["sha256"], f"Input differs: {key}"
            )
        plan = json.loads((root / self.bank / self.task / "plan.json").read_bytes())
        require(
            plan["task"] == self.task and plan["physical_execution_authorized"] is False,
            "Simulation-only plan required",
        )
        return len(selected)

    def require_sandbox(self) -> None:
        """The authorized lab wrapper remaps temporary files onto this data volume."""
        root = self.workspace
        require(__debug__, "Run the simulator with Python assertions enabled")
        require(
            os.name == "posix" and os.environ.get("F") == str(root), "Enter the trusted data-volume environment first"
        )
        require(root.stat().st_dev != Path("/").stat().st_dev, "The system drive cannot contain the workspace")
        for folder in (Path("/tmp"), Path.home(), Path(os.environ["TMPDIR"])):
            require(folder.stat().st_dev == root.stat().st_dev, "Temporary storage must be on the data volume")
        if self.name:
            require(os.environ.get("FSLOT") == f"gpu{self.gpu}", "Use the cache slot for the selected GPU")
            require(
                self.output.resolve() == self.output and not self.output.exists(),
                "Run directory already used or linked",
            )
            require(self.output.parent.resolve().is_relative_to(root), "Output escapes the data workspace")
            require(not (root / "PAUSE").exists(), "Dispatch paused by the workspace owner")
