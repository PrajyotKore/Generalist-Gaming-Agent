"""Runtime configuration and latency/memory budgets for GGA v1.0."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv_if_present() -> None:
    """Lightweight zero-dependency .env loader for local development (never runs on Kaggle)."""
    if Path("/kaggle/working").is_dir():
        return
    for candidate in (Path.cwd() / ".env", Path(__file__).resolve().parent.parent / ".env"):
        try:
            if candidate.is_file():
                for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip("'").strip('"')
                    if key and key not in os.environ:
                        os.environ[key] = val
                break
        except OSError:
            pass


_load_dotenv_if_present()


def _default_api_key() -> str:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""


@dataclass(slots=True)
class AgentConfig:
    """Multi-mode configuration: Local Zero-LLM CPU, Local Gemma 4 API, and Offline Kaggle vLLM."""

    # Backend selection:
    # - "auto": probes localhost vLLM -> checks GEMINI_API_KEY (local only) -> falls back to "heuristic_cv"
    # - "gemma_api": forces Google AI Studio / Gemini API with Gemma 4 (local testing)
    # - "vllm": forces localhost OpenAI-compatible vLLM server (Kaggle GPU)
    # - "heuristic_cv": forces Zero-LLM deterministic CPU backend
    slow_backend: str = field(default_factory=lambda: os.environ.get("GGA_SLOW_BACKEND", "auto"))

    # Offline vLLM settings (Kaggle NVIDIA RTX Pro 6000 96 GB)
    vllm_base_url: str = field(default_factory=lambda: os.environ.get("GGA_VLLM_URL", "http://127.0.0.1:8000/v1"))
    vllm_model: str = field(default_factory=lambda: os.environ.get("GGA_VLLM_MODEL", ""))
    vllm_timeout_s: float = field(default_factory=lambda: float(os.environ.get("GGA_VLLM_TIMEOUT_S", "4.5")))
    vllm_max_image_dim: int = field(default_factory=lambda: int(os.environ.get("GGA_VLLM_MAX_DIM", "512")))

    # Local Gemma 4 API settings via Google AI Studio (0 GB local VRAM; disabled automatically on Kaggle)
    # Supported multimodal Gemma 4 IDs: "gemma-4-26b-a4b-it" (fast MoE) or "gemma-4-31b-it" (31B dense)
    gemini_api_key: str = field(default_factory=_default_api_key)
    gemma_api_model: str = field(default_factory=lambda: os.environ.get("GGA_GEMMA_MODEL", "gemma-4-26b-a4b-it"))
    gemini_api_base: str = field(
        default_factory=lambda: os.environ.get(
            "GGA_GEMINI_API_BASE", "https://generativelanguage.googleapis.com/v1beta"
        )
    )
    gemini_timeout_s: float = field(default_factory=lambda: float(os.environ.get("GGA_GEMINI_TIMEOUT_S", "15.0")))
    gemma_thinking_level: str = field(default_factory=lambda: os.environ.get("GGA_GEMMA_THINKING_LEVEL", "MINIMAL"))

    # Optional simulated latency (seconds) for local FMEA stress-testing of async races
    simulated_slow_latency_s: float = field(
        default_factory=lambda: float(os.environ.get("GGA_SIM_SLOW_LATENCY_S", "0.0"))
    )

    # Fast-path & CPU guardrail budgets (target <130 ms total step() to hit lag=1 grid point)
    thumb_width: int = 160
    thumb_height: int = 100
    ring_buffer_size: int = 40                 # ~8.0 s at 200 ms grid cadence
    scene_cut_delta_threshold: float = 0.36    # normalized L1 delta triggering epoch increment
    micro_stuck_delta_threshold: float = 0.0008
    micro_stuck_ticks: int = 10                # ~2.0 s of near-zero frame delta
    phash_hamming_radius: int = 4              # 64-bit dHash bucket tolerance
    macro_loop_revisits: int = 3               # 3+ revisits with 0 HUD progress -> loop alert
    macro_loop_min_span_s: float = 3.5

    # ADR-04: Interruptible short sequence limits
    reflex_max_seq_steps: int = 6              # 4-6 steps (~200-350 ms) for reflex/action genres
    strategy_max_seq_steps: int = 10           # slightly longer pointer chains for menus/strategy
    hazard_preempt_radius_frac: float = 0.14   # normalized playfield radius around avatar

    # ADR-02 / FMEA-2: Bounded Failure Scratchpad limits
    scratchpad_max_rules: int = 8
    scratchpad_ttl_s: float = 150.0            # 2.5 minutes TTL decay to prevent permanent poisoning
    hard_guardrail_strikes: int = 2            # 1 = hypothesis, 2+ = hard guardrail

    # Slow-path cadence
    system2_plan_interval_s: float = 2.0       # minimum interval between routine System 2 plans
    discovery_phase_s: float = 20.0            # Phase 1 mechanic discovery window

    # Logging & diagnostics
    max_restarts_per_episode: int = 3          # cap reload/relaunch opener retries
    enable_verbose_meta: bool = True
