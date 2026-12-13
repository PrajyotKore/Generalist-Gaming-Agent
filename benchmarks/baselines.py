"""Standardized baseline agents for paired apples-to-apples local benchmarking.

Provides:
- `idle`           : Always returns `skip` (verifies 0.000 scoring floor)
- `random`         : Deterministic seeded random valid actions (keys & interior clicks)
- `kaggle_starter` : Official competition starter template (`DataSet/submission/agent.py`)
- `gga_cpu`        : GGA v1.0 Asynchronous Dual-System (Zero-LLM HeuristicCVSlowBackend)
- `gga_gemma4`     : GGA v1.0 Asynchronous Dual-System + Gemma 4 Multimodal Slow Path
"""
from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = REPO_ROOT / "DataSet"
for _p in (str(REPO_ROOT), str(DATASET_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gga.protocol import Action, Observation, ToolSpec

from gga_agent.agent import Agent as GGAAgent
from gga_agent.config import AgentConfig


class IdleAgent:
    """Does nothing (replies `skip` every turn) — theoretical 0.000 scoring floor."""

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        return Action("skip", {}, {"baseline": "idle"})

    def close(self) -> None:
        pass


class RandomAgent:
    """Seeded uniform random valid policy across common keys and viewport clicks."""

    KEYS = ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space", "Enter", "w", "a", "s", "d", "q", "e", "r")

    def __init__(self, seed: int = 42) -> None:
        self._rng = random.Random(seed)
        self._last_elapsed = float("inf")

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        if obs.elapsed_s < self._last_elapsed:
            self._rng.seed(42)
        self._last_elapsed = obs.elapsed_s

        w = int((obs.info or {}).get("width") or 640)
        h = int((obs.info or {}).get("height") or 640)
        choice = self._rng.random()
        if choice < 0.72:
            key = self._rng.choice(self.KEYS)
            return Action("press_key", {"key": key, "hold_ms": 100}, {"baseline": "random"})
        if choice < 0.94:
            x = self._rng.randint(int(w * 0.1), max(int(w * 0.1) + 1, int(w * 0.9) - 1))
            y = self._rng.randint(int(h * 0.1), max(int(h * 0.1) + 1, int(h * 0.9) - 1))
            return Action("click", {"x": x, "y": y}, {"baseline": "random"})
        return Action("skip", {}, {"baseline": "random"})

    def close(self) -> None:
        pass


def load_kaggle_starter() -> Any:
    """Load the official organizer template from DataSet/submission/agent.py."""
    starter_path = DATASET_ROOT / "submission" / "agent.py"
    spec = importlib.util.spec_from_file_location("official_kaggle_starter", str(starter_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load starter agent at {starter_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["official_kaggle_starter"] = mod
    spec.loader.exec_module(mod)
    return mod.Agent()


def build_agent(name: str, gemma_model: str | None = None) -> Any:
    """Instantiate any benchmark competitor by canonical name."""
    key = name.strip().lower()
    if key == "idle":
        return IdleAgent()
    if key == "random":
        return RandomAgent(seed=42)
    if key == "kaggle_starter":
        return load_kaggle_starter()
    if key == "gga_cpu":
        return GGAAgent(AgentConfig(slow_backend="heuristic_cv"))
    if key == "gga_gemma4":
        cfg = AgentConfig(slow_backend="gemma_api")
        if gemma_model:
            cfg.gemma_api_model = gemma_model
        return GGAAgent(cfg)
    raise ValueError(f"Unknown agent {name!r}; expected one of: idle, random, kaggle_starter, gga_cpu, gga_gemma4")
