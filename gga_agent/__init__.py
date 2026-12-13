"""Generalist Gaming Agent (GGA) v1.0 — Asynchronous Dual-System Architecture.

Designed for 100% offline execution on Kaggle (NVIDIA RTX Pro 6000, 96 GB VRAM)
with full Zero-LLM local CPU replication and deterministic guardrails.
"""

from .config import AgentConfig
from .agent import Agent

__all__ = ["Agent", "AgentConfig"]
__version__ = "1.0.0"
