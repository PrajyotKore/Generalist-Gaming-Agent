"""Generalist Gaming Agent (GGA) v1.0 — Standalone Competition Submission.

Asynchronous Dual-System Real-Time Control with Parallel Failure-Memory &
Deterministic CPU Guardrails (API v1.3).
- Fast Path (System 1): <50 ms CPU reactive visuomotor executor + short preemptible sequences
- Deterministic CPU Guardrail Layer: <5 ms RingBuffer, EpochID, pHash Loop Map, HUD Delta
- Slow Path (System 2 + Failure Critic): Serialized background queue auto-connecting to
  offline vLLM (localhost:8000) on Kaggle RTX Pro 6000 with Zero-LLM CPU fallback.
"""
from __future__ import annotations

from collections import Counter
from collections import deque
from dataclasses import dataclass
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import base64
import io
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request

from PIL import Image
import numpy as np

def _bootstrap_gga_sys_path() -> None:
    """Ensure GGA harness is on sys.path (follows /kaggle/input symlinks on Python <=3.12)."""
    from pathlib import Path as _Path
    try:
        import gga.protocol  # noqa: F401
        return
    except ImportError:
        pass
    _cands = []
    if os.environ.get('GGA_ROOT'):
        _cands.append(_Path(os.environ['GGA_ROOT']))
    _cands.extend([
        _Path('/kaggle/input/generalist-gaming-agent'),
        _Path('/kaggle/input/competitions/generalist-gaming-agent'),
        _Path.cwd(),
        _Path.cwd() / 'DataSet',
        _Path.cwd().parent / 'DataSet',
    ])
    for _c in _cands:
        if (_c / 'gga' / 'protocol.py').is_file():
            sys.path.insert(0, str(_c))
            return
    _inp = _Path('/kaggle/input')
    if _inp.is_dir():
        for _dp, _dns, _ in os.walk(str(_inp), followlinks=True):
            _p = _Path(_dp)
            if (_p / 'gga' / 'protocol.py').is_file():
                sys.path.insert(0, str(_p))
                return
            _rel_depth = len(_p.relative_to(_inp).parts)
            if _rel_depth >= 4:
                _dns[:] = []
            else:
                _dns[:] = [d for d in _dns if d not in ('assets', 'kit', 'browsers', 'debs', 'wheels', '.git')]


_bootstrap_gga_sys_path()
from gga.protocol import Action, Observation, ToolSpec, fallback_action, normalize_key, valid_key, validate


# ===========================================================================
# MODULE: config.py
# ===========================================================================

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


# ===========================================================================
# MODULE: brief_parser.py
# ===========================================================================

COLOR_NAMES = (
    "green", "orange", "blue", "red", "yellow", "purple",
    "cyan", "pink", "white", "gold", "silver",
)

Archetype = str  # "TURN_BASED_GRID" | "TWIN_STICK_SHOOTER" | "POINTER_STRATEGY" | "REFLEX_STEER" | "HYBRID_EXPLORER"


@dataclass(slots=True)
class ControlProfile:
    """Structured zero-shot control and objective schema parsed from obs.info."""

    archetype: Archetype = "HYBRID_EXPLORER"
    movement_keys: tuple[str, ...] = ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")
    alt_movement_keys: tuple[str, ...] = ()
    action_hotkeys: tuple[str, ...] = ()
    start_triggers: tuple[str, ...] = ("Space", "Enter", "click_center")
    restart_triggers: tuple[str, ...] = ("Space", "Enter", "click_center")

    is_turn_based: bool = False
    wait_for_animation: bool = False
    mouse_aim: bool = False
    hold_left_fire: bool = False
    click_to_act: bool = False
    right_click_act: bool = False
    drag_enabled: bool = False
    scroll_enabled: bool = False
    avoid_window_edges: bool = False
    centered_square_playfield: bool = False

    stay_colors: tuple[str, ...] = ()
    collect_colors: tuple[str, ...] = ()
    avoid_colors: tuple[str, ...] = ()

    raw_description: str = ""
    raw_controls: str = ""


_KEY_TOKEN_MAP = {
    "space": "Space",
    "spacebar": "Space",
    "enter": "Enter",
    "return": "Enter",
    "escape": "Escape",
    "esc": "Escape",
    "tab": "Tab",
    "shift": "Shift",
    "up": "ArrowUp",
    "down": "ArrowDown",
    "left": "ArrowLeft",
    "right": "ArrowRight",
}


def _extract_colors(text: str, verbs_pattern: str) -> list[str]:
    """Extract color adjectives appearing in clauses governed by target verbs."""
    found: list[str] = []
    # Split on clause/list boundaries (., ;, ,, "and", "while") so multi-part objectives stay isolated
    clauses = re.split(r"[,.;]|\band\b|\bwhile\b", text.lower())
    for clause in clauses:
        if re.search(verbs_pattern, clause):
            for color in COLOR_NAMES:
                if re.search(rf"\b{color}\b", clause) and color not in found:
                    found.append(color)
    return found


def _parse_start_triggers(controls: str) -> list[str]:
    low = controls.lower()
    triggers: list[str] = []

    # Check first sentence / explicit start clauses
    if re.search(r"click\s+['\"]?play['\"]?\s*(to\s+start|\.|,|$)", low) or re.search(
        r"\bclick\s+['\"]?(start|begin|play)['\"]?", low
    ):
        triggers.append("click_button")
    if re.search(r"press\s+space\s+to\s+(start|begin|play)", low):
        triggers.append("Space")
    if re.search(r"press\s+enter\s+to\s+(start|begin|play)", low):
        triggers.append("Enter")
    if re.search(r"press\s+any\s+key\s+to\s+(begin|start|play)", low):
        triggers.append("Space")

    # Fallback universal openers if nothing specific matched
    if not triggers:
        triggers = ["click_button", "Space", "Enter"]
    else:
        # Add safe secondary fallbacks in case title screen needs focus first
        if "click_button" in triggers and "Space" not in triggers:
            triggers.append("click_center")
        elif "Space" in triggers and "Enter" not in triggers:
            triggers.append("Enter")
    return triggers


def _parse_restart_triggers(controls: str, start_triggers: list[str]) -> list[str]:
    low = controls.lower()
    restarts: list[str] = []

    # Explicit "press 'R' to restart / play again"
    m_key = re.search(
        r"press\s+['\"]?([a-z0-9]|space|enter)['\"]?\s+to\s+(restart|play\s+again|retry|try\s+again)",
        low,
    )
    if m_key:
        tok = m_key.group(1)
        restarts.append(_KEY_TOKEN_MAP.get(tok, tok))

    # Explicit "after a battle click OK, then PLAY" or "click retry / ok"
    if re.search(r"click\s+['\"]?ok['\"]?\s*,?\s*then\s+['\"]?play['\"]?", low):
        restarts.extend(["click_button", "click_center"])
    elif re.search(r"click\s+['\"]?(play|retry|restart|try\s+again)['\"]?\s+again", low):
        restarts.append("click_button")

    # Explicit "press Space ... and again after dying"
    if re.search(r"space.*again\s+after\s+(dying|death|losing|game\s+over)", low):
        if "Space" not in restarts:
            restarts.insert(0, "Space")

    for t in start_triggers:
        if t not in restarts:
            restarts.append(t)
    return restarts


def parse_brief(description: str, controls: str) -> ControlProfile:
    """Zero-shot parse of description + controls into a structured ControlProfile."""
    desc = (description or "").strip()
    ctrl = (controls or "").strip()
    combined = f"{desc} {ctrl}".lower()
    ctrl_low = ctrl.lower()

    has_wasd = bool(re.search(r"\bwasd\b", ctrl_low))
    has_arrows = bool(re.search(r"\barrow\s+keys?\b|\barrows\b", ctrl_low))
    arrows_scroll_only = bool(re.search(r"arrow\s+keys?\s+scroll", ctrl_low))

    if has_wasd and has_arrows and not arrows_scroll_only:
        movement_keys = ("w", "s", "a", "d")
        alt_movement_keys = ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")
    elif has_wasd:
        movement_keys = ("w", "s", "a", "d")
        alt_movement_keys = ()
    elif has_arrows and not arrows_scroll_only:
        movement_keys = ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")
        alt_movement_keys = ()
    else:
        movement_keys = ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")
        alt_movement_keys = ("w", "s", "a", "d")

    # Extract explicit single-letter hotkeys like "press Q, W, E or R to build"
    hotkeys: list[str] = []
    for m in re.finditer(r"press\s+((?:[a-z0-9]\s*(?:,\s*|\s+or\s+|\s+and\s+))*[a-z0-9])\s+to\s+(\w+)", ctrl_low):
        verb = m.group(2)
        if verb not in ("start", "begin", "restart", "retry"):
            tokens = re.findall(r"\b[a-z0-9]\b", m.group(1))
            for tok in tokens:
                if tok not in hotkeys:
                    hotkeys.append(tok)

    is_turn_based = bool(
        re.search(r"\bturn-based\b|\bone\s+grid\s+step\s+per\s+press\b|\bper\s+turn\b", combined)
    )
    wait_for_animation = is_turn_based or bool(
        re.search(r"while\s+.*animating\s+are\s+ignored|wait\s+for\s+.*animation", combined)
    )
    mouse_aim = bool(re.search(r"(move|use)\s+(the\s+)?(mouse|pointer|cursor)\s+to\s+aim|\baim\b.*mouse", ctrl_low))
    hold_left_fire = bool(
        re.search(r"hold\s+(the\s+)?left\s+mouse\s+button\s+to\s+(fire|shoot|attack)", ctrl_low)
    )
    click_to_act = bool(
        re.search(r"left-click|click\s+a\s+\w+|click\s+to\s+(dig|build|select|place|shoot|fire|move)", ctrl_low)
    )
    right_click_act = bool(re.search(r"right-click", ctrl_low))
    drag_enabled = bool(re.search(r"\bdrag\b", ctrl_low))
    scroll_enabled = bool(re.search(r"\bscroll\s+wheel\b|\bmouse\s+wheel\b|\bzoom\b", ctrl_low))
    avoid_window_edges = bool(
        re.search(r"(edge|border)s?\s+scrolls?\s+(the\s+)?camera|resting\s+at\s+a\s+window\s+edge", ctrl_low)
    )
    centered_square_playfield = bool(
        re.search(r"playfield\s+is\s+the\s+square\s+in\s+the\s+cent(re|er)", combined)
    )

    # Zero-shot archetype classification
    if is_turn_based:
        archetype: Archetype = "TURN_BASED_GRID"
    elif mouse_aim and (hold_left_fire or click_to_act) and (has_wasd or has_arrows):
        archetype = "TWIN_STICK_SHOOTER"
    elif (click_to_act or right_click_act or drag_enabled) and (hotkeys or arrows_scroll_only or avoid_window_edges):
        archetype = "POINTER_STRATEGY"
    elif (has_arrows or has_wasd) and not click_to_act and not drag_enabled:
        archetype = "REFLEX_STEER"
    else:
        archetype = "HYBRID_EXPLORER"

    start_triggers = _parse_start_triggers(ctrl)
    restart_triggers = _parse_restart_triggers(ctrl, start_triggers)

    stay_colors = _extract_colors(desc, r"\b(stay\s+on|follow|keep\s+on|remain\s+on)\b")
    collect_colors = _extract_colors(
        desc, r"\b(collect|gather|pick\s+up|grab|heal|healing|nutrients|power|reach)\b"
    )
    avoid_colors = _extract_colors(desc, r"\b(avoid|dodge|evade|watch\s+out|hazard|danger|enemy)\b")
    # Disambiguate if a single clause matched multiple color buckets
    avoid_set = set(avoid_colors) - set(stay_colors)
    collect_set = [c for c in collect_colors if c not in avoid_set and c not in stay_colors]

    return ControlProfile(
        archetype=archetype,
        movement_keys=tuple(movement_keys),
        alt_movement_keys=tuple(alt_movement_keys),
        action_hotkeys=tuple(hotkeys),
        start_triggers=tuple(start_triggers),
        restart_triggers=tuple(restart_triggers),
        is_turn_based=is_turn_based,
        wait_for_animation=wait_for_animation,
        mouse_aim=mouse_aim,
        hold_left_fire=hold_left_fire,
        click_to_act=click_to_act,
        right_click_act=right_click_act,
        drag_enabled=drag_enabled,
        scroll_enabled=scroll_enabled,
        avoid_window_edges=avoid_window_edges,
        centered_square_playfield=centered_square_playfield,
        stay_colors=tuple(stay_colors),
        collect_colors=tuple(collect_set),
        avoid_colors=tuple(c for c in avoid_colors if c in avoid_set),
        raw_description=desc,
        raw_controls=ctrl,
    )


# ===========================================================================
# MODULE: guardrails.py
# ===========================================================================

def hamming64(a: int, b: int) -> int:
    """Bitwise Hamming distance between two 64-bit perceptual hashes."""
    return int((a ^ b).bit_count())


def compute_dhash64(gray_2d: np.ndarray) -> int:
    """Compute a 64-bit horizontal gradient difference hash from a 2D float/uint8 array."""
    h, w = gray_2d.shape
    ys = np.linspace(0, h - 1, 8, dtype=np.int32)
    xs = np.linspace(0, w - 1, 9, dtype=np.int32)
    grid = gray_2d[np.ix_(ys, xs)]
    bits = (grid[:, 1:] > grid[:, :-1]).ravel()
    val = 0
    for bit in bits:
        val = (val << 1) | int(bool(bit))
    return val


@dataclass(slots=True)
class FrameFeatures:
    """Compact visual representation computed in <3 ms on CPU."""

    width: int
    height: int
    thumb_rgb: np.ndarray               # (H_t, W_t, 3) uint8
    thumb_gray: np.ndarray              # (H_t, W_t) float32 in [0, 1]
    playfield_dhash: int                # 64-bit dHash of interior playfield
    full_dhash: int                     # 64-bit dHash of entire viewport
    hud_signature: np.ndarray           # 1D float32 HUD band summary
    intra_motion: np.ndarray | None     # (H_t, W_t) float32 motion within obs.frames
    ui_buttons: list[tuple[float, float, float]]  # [(norm_x, norm_y, score), ...]
    lowres_jpeg: bytes                  # compact JPEG (~4-8 KB) for RingBuffer / VLM


def detect_ui_buttons(thumb_gray: np.ndarray) -> list[tuple[float, float, float]]:
    """Locate prominent high-contrast UI button boxes in the safe screen interior.

    Used zero-shot for 'Click Play', 'Click OK', 'Start' menus without OCR cold-starts.
    Returns candidate centers as (norm_x, norm_y, contrast_score) sorted best-first.
    """
    h, w = thumb_gray.shape
    # Compute horizontal and vertical gradient magnitudes
    gx = np.abs(thumb_gray[:, 2:] - thumb_gray[:, :-2])
    gy = np.abs(thumb_gray[2:, :] - thumb_gray[:-2, :])
    edge = gx[1:-1, :] + gy[:, 1:-1]  # (h-2, w-2)

    candidates: list[tuple[float, float, float]] = []
    bg_median = float(np.median(thumb_gray))

    # Scan coarse windows across the central 70% width x 76% height (avoiding edges)
    win_h, win_w = max(6, h // 11), max(14, w // 8)
    y_start, y_end = int(h * 0.14), int(h * 0.88) - win_h
    x_start, x_end = int(w * 0.18), int(w * 0.82) - win_w
    step_y, step_x = max(3, win_h // 2), max(4, win_w // 2)

    for y in range(y_start, max(y_start + 1, y_end), step_y):
        for x in range(x_start, max(x_start + 1, x_end), step_x):
            patch = thumb_gray[y : y + win_h, x : x + win_w]
            epatch = edge[max(0, y - 1) : min(edge.shape[0], y + win_h - 1),
                          max(0, x - 1) : min(edge.shape[1], x + win_w - 1)]
            if epatch.size == 0:
                continue
            contrast = float(np.mean(epatch))
            lum_diff = abs(float(np.mean(patch)) - bg_median)
            # Prefer horizontally centered UI boxes (typical Play / Start / OK buttons)
            nx = (x + 0.5 * win_w) / w
            ny = (y + 0.5 * win_h) / h
            center_bonus = 1.0 - 0.65 * abs(nx - 0.5)
            score = (contrast * 1.8 + lum_diff * 0.9) * center_bonus
            if score > 0.085:
                candidates.append((nx, ny, score))

    candidates.sort(key=lambda item: item[2], reverse=True)
    # Non-maximum suppression so distinct buttons are returned
    picked: list[tuple[float, float, float]] = []
    for nx, ny, sc in candidates:
        if all((nx - px) ** 2 + (ny - py) ** 2 > 0.012 for px, py, _ in picked):
            picked.append((nx, ny, sc))
        if len(picked) >= 5:
            break
    return picked


def extract_frame_features(
    image_jpeg: bytes,
    frames: list[tuple[float, bytes]] | None,
    viewport_w: int,
    viewport_h: int,
    config: AgentConfig,
) -> FrameFeatures:
    """Decode JPEG frame once into compact NumPy arrays and extract guardrail features."""
    tw, th = config.thumb_width, config.thumb_height
    with Image.open(io.BytesIO(image_jpeg)) as im:
        rgb_im = im.convert("RGB")
        actual_w, actual_h = rgb_im.size
        w = viewport_w or actual_w
        h = viewport_h or actual_h
        thumb_im = rgb_im.resize((tw, th), Image.Resampling.BILINEAR)
        thumb_rgb = np.asarray(thumb_im, dtype=np.uint8)

        # Save a tiny JPEG (~5 KB) for RingBuffer / Critic without holding raw 1600x1000 frames
        buf = io.BytesIO()
        vlm_w = min(actual_w, config.vllm_max_image_dim)
        vlm_h = max(1, int(round(actual_h * (vlm_w / max(1, actual_w)))))
        rgb_im.resize((vlm_w, vlm_h), Image.Resampling.BILINEAR).save(buf, format="JPEG", quality=72)
        lowres_jpeg = buf.getvalue()

    thumb_gray = (
        0.299 * thumb_rgb[:, :, 0].astype(np.float32)
        + 0.587 * thumb_rgb[:, :, 1].astype(np.float32)
        + 0.114 * thumb_rgb[:, :, 2].astype(np.float32)
    ) / 255.0

    # Playfield interior slice (excludes top/bottom 12% HUD strips & side borders)
    y0, y1 = int(th * 0.12), int(th * 0.88)
    x0, x1 = int(tw * 0.10), int(tw * 0.90)
    playfield_dhash = compute_dhash64(thumb_gray[y0:y1, x0:x1])
    full_dhash = compute_dhash64(thumb_gray)

    # HUD signature: quantized block means + high-frequency edge energy of top & bottom HUD bands
    top_band = thumb_gray[: max(4, int(th * 0.13)), :]
    bot_band = thumb_gray[min(th - 4, int(th * 0.87)) :, :]
    w8 = (tw // 8) * 8
    top_blocks = top_band[:, :w8].reshape(top_band.shape[0], 8, -1).mean(axis=(0, 2))
    bot_blocks = bot_band[:, :w8].reshape(bot_band.shape[0], 8, -1).mean(axis=(0, 2))
    raw_edges = np.abs(np.diff(top_band, axis=1))
    ew8 = (raw_edges.shape[1] // 8) * 8
    top_edges = raw_edges[:, :ew8].reshape(raw_edges.shape[0], 8, -1).mean(axis=(0, 2))
    hud_signature = np.concatenate([top_blocks, bot_blocks, top_edges]).astype(np.float32)

    # Intra-observation motion from obs.frames[0] -> obs.frames[-1] (if >=2 frames provided)
    intra_motion: np.ndarray | None = None
    if frames and len(frames) >= 2 and frames[0][1] and frames[0][1] != image_jpeg:
        try:
            with Image.open(io.BytesIO(frames[0][1])) as im0:
                t0_rgb = np.asarray(
                    im0.convert("RGB").resize((tw, th), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
            intra_motion = np.mean(np.abs(thumb_rgb.astype(np.float32) - t0_rgb), axis=2) / 255.0
        except Exception:
            intra_motion = None

    ui_buttons = detect_ui_buttons(thumb_gray)
    return FrameFeatures(
        width=w,
        height=h,
        thumb_rgb=thumb_rgb,
        thumb_gray=thumb_gray,
        playfield_dhash=playfield_dhash,
        full_dhash=full_dhash,
        hud_signature=hud_signature,
        intra_motion=intra_motion,
        ui_buttons=ui_buttons,
        lowres_jpeg=lowres_jpeg,
    )


@dataclass(slots=True)
class TickRecord:
    """One entry in the 5-10 s RollingRingBuffer for causal before-and-after replay."""

    turn: int
    elapsed_s: float
    epoch_id: int
    playfield_dhash: int
    full_dhash: int
    pixel_delta: float
    hud_delta: float
    action_tool: str
    action_params: dict[str, Any]
    thumb_rgb: np.ndarray
    lowres_jpeg: bytes


class RollingRingBuffer:
    """Bounded RAM ring buffer holding recent (frame, action, HUD, epoch_id) tuples."""

    def __init__(self, maxlen: int = 40) -> None:
        self._buf: deque[TickRecord] = deque(maxlen=maxlen)

    def clear(self) -> None:
        self._buf.clear()

    def append(self, rec: TickRecord) -> None:
        self._buf.append(rec)

    def __len__(self) -> int:
        return len(self._buf)

    @property
    def latest(self) -> TickRecord | None:
        return self._buf[-1] if self._buf else None

    def recent(self, k: int = 4) -> list[TickRecord]:
        if not self._buf:
            return []
        items = list(self._buf)
        return items[-k:]


@dataclass(slots=True)
class FailureEvent:
    """Deterministic failure or loop trigger emitted by the CPU Guardrail Layer."""

    kind: str                       # "ACTION_REFUSED" | "HARNESS_RELOAD" | "MENU_RETURN" | "MICRO_STUCK" | "MACRO_LOOP"
    reason: str
    epoch_id: int
    elapsed_s: float
    context_dhash: int
    mini_clip: list[TickRecord] = field(default_factory=list)


@dataclass(slots=True)
class GuardrailReport:
    """Per-tick output of the Deterministic CPU Guardrail Layer."""

    epoch_id: int
    epoch_changed: bool
    epoch_reason: str
    is_new_game: bool
    is_reload: bool
    pixel_delta: float
    hud_delta: float
    hud_progress_total: int
    micro_stuck_streak: int
    macro_loop_count: int
    in_start_or_menu: bool
    turn: int = 0
    restarts: int = 0
    failure_event: FailureEvent | None = None


class GuardrailLayer:
    """Sub-5 ms Deterministic CPU Guardrail Layer (Section 4.1 of Architecture Doc)."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.ring = RollingRingBuffer(maxlen=config.ring_buffer_size)
        self.epoch_id: int = 1
        self.game_index: int = 0
        self.turn: int = 0
        self.restarts: int = 0
        self.last_elapsed_s: float = float("inf")

        self._prev_gray: np.ndarray | None = None
        self._prev_hud: np.ndarray | None = None
        self._initial_menu_dhash: int | None = None
        self._initial_menu_gray: np.ndarray | None = None
        self._gameplay_started: bool = False
        self._micro_stuck_streak: int = 0
        self._hud_progress_total: int = 0
        self._last_hud_progress_turn: int = 0
        self._last_failure_turn: int = -10

        # Perceptual-hash visitation map: canonical_hash -> list of elapsed_s visits
        self._visitation_map: dict[int, list[float]] = {}
        self._visitation_progress_stamp: dict[int, int] = {}

    def reset_for_new_game(self) -> None:
        """Reset all per-game tracking while keeping epoch_id strictly monotonic across games."""
        self.ring.clear()
        self.game_index += 1
        self.epoch_id += 1
        self.turn = 0
        self.restarts = 0
        self._prev_gray = None
        self._prev_hud = None
        self._initial_menu_dhash = None
        self._initial_menu_gray = None
        self._gameplay_started = False
        self._micro_stuck_streak = 0
        self._hud_progress_total = 0
        self._last_hud_progress_turn = 0
        self._last_failure_turn = -10
        self._visitation_map.clear()
        self._visitation_progress_stamp.clear()

    def _menu_diff(self, features: FrameFeatures) -> float:
        if self._initial_menu_gray is None:
            return 1.0
        return float(np.mean(np.abs(features.thumb_gray - self._initial_menu_gray) > 0.08))

    def _find_or_create_bucket(self, dhash: int) -> int:
        radius = self.config.phash_hamming_radius
        for existing in self._visitation_map:
            if hamming64(dhash, existing) <= radius:
                return existing
        self._visitation_map[dhash] = []
        return dhash

    def update(
        self,
        elapsed_s: float,
        last_action: dict[str, Any] | None,
        features: FrameFeatures,
        prev_dispatched_tool: str,
        prev_dispatched_params: dict[str, Any],
    ) -> GuardrailReport:
        """Run all deterministic CPU checks for the current tick (<2 ms after decode)."""
        last_act = last_action or {}
        is_new_game = elapsed_s < self.last_elapsed_s or (
            elapsed_s == self.last_elapsed_s and not last_act
        )
        epoch_changed = False
        epoch_reason = ""
        is_reload = False

        if is_new_game:
            self.reset_for_new_game()
            epoch_changed = True
            epoch_reason = "new_game"
        else:
            dropped = last_act.get("dropped") or []
            if any(isinstance(d, dict) and d.get("code") in ("reload", "relaunch") for d in dropped):
                is_reload = True
                self.restarts += 1
                self.epoch_id += 1
                epoch_changed = True
                epoch_reason = "harness_reload"
                self._gameplay_started = False
                self._micro_stuck_streak = 0

        self.last_elapsed_s = elapsed_s
        self.turn += 1

        # Record initial title/menu screen perceptual hash on turn 1
        if self.turn == 1 or (is_reload and self._initial_menu_dhash is None):
            self._initial_menu_dhash = features.full_dhash
            self._initial_menu_gray = features.thumb_gray

        # Pixel & HUD deltas
        if self._prev_gray is None:
            pixel_delta = 0.0
            hud_delta = 0.0
        else:
            pixel_delta = float(np.mean(np.abs(features.thumb_gray - self._prev_gray)))
            hud_delta = float(np.mean(np.abs(features.hud_signature - self._prev_hud)))

        self._prev_gray = features.thumb_gray
        self._prev_hud = features.hud_signature

        # Detect gameplay departure from initial title screen
        if (
            not self._gameplay_started
            and self._initial_menu_dhash is not None
            and self.turn > 2
            and (
                self._menu_diff(features) > 0.012
                or pixel_delta > 0.045
            )
        ):
            self._gameplay_started = True
            if not epoch_changed:
                self.epoch_id += 1
                epoch_changed = True
                epoch_reason = "gameplay_started"

        # Epoch transition on major scene cut (death, respawn, level load, dialog pop)
        if not epoch_changed and self.turn > 2 and pixel_delta >= self.config.scene_cut_delta_threshold:
            self.epoch_id += 1
            epoch_changed = True
            epoch_reason = f"scene_cut({pixel_delta:.2f})"
            self._micro_stuck_streak = 0

        # Track HUD progress proxy (non-trivial HUD change without full-screen scene cut)
        if 0.008 <= hud_delta and hud_delta >= 0.6 * pixel_delta and pixel_delta < self.config.scene_cut_delta_threshold:
            self._hud_progress_total += 1
            self._last_hud_progress_turn = self.turn

        # Micro-stuck streak counter (ignoring pure passive wait/skip while a sequence runs)
        if self.turn > 1 and pixel_delta < self.config.micro_stuck_delta_threshold:
            self._micro_stuck_streak += 1
        else:
            self._micro_stuck_streak = 0

        # Append current frame + previous dispatched action to RingBuffer
        rec = TickRecord(
            turn=self.turn,
            elapsed_s=elapsed_s,
            epoch_id=self.epoch_id,
            playfield_dhash=features.playfield_dhash,
            full_dhash=features.full_dhash,
            pixel_delta=pixel_delta,
            hud_delta=hud_delta,
            action_tool=prev_dispatched_tool,
            action_params=dict(prev_dispatched_params),
            thumb_rgb=features.thumb_rgb,
            lowres_jpeg=features.lowres_jpeg,
        )
        self.ring.append(rec)

        # Perceptual-hash visitation loop detector (FMEA-4)
        bucket = self._find_or_create_bucket(features.playfield_dhash)
        prev_prog = self._visitation_progress_stamp.get(bucket, self._hud_progress_total)
        if self._hud_progress_total > prev_prog:
            # Progress happened since last visit to this state -> reset loop counter!
            self._visitation_map[bucket] = [elapsed_s]
        else:
            visits = self._visitation_map[bucket]
            # Only count as a fresh revisit if separated by >= 0.8 s (avoid counting consecutive static frames twice)
            if not visits or (elapsed_s - visits[-1]) >= 0.8:
                visits.append(elapsed_s)
        self._visitation_progress_stamp[bucket] = self._hud_progress_total

        visits = self._visitation_map[bucket]
        span_s = (visits[-1] - visits[0]) if len(visits) >= 2 else 0.0
        macro_loop_count = len(visits) if span_s >= self.config.macro_loop_min_span_s else 0

        # Check if we returned to the initial start/menu screen after gameplay started
        returned_to_menu = (
            self._gameplay_started
            and self._initial_menu_dhash is not None
            and self._menu_diff(features) <= 0.002
        )
        if returned_to_menu:
            self._gameplay_started = False
            if not epoch_changed:
                self.epoch_id += 1
                epoch_changed = True
                epoch_reason = "menu_or_death_return"

        in_start_or_menu = (not self._gameplay_started) or returned_to_menu

        # Deterministic Failure Trigger (ADR-06)
        failure_event: FailureEvent | None = None
        mini_clip = self.ring.recent(4)

        if last_act and last_act.get("ok") is False:
            err = str(last_act.get("error") or "refused")
            if "episode is stopped" not in err:
                failure_event = FailureEvent(
                    kind="ACTION_REFUSED",
                    reason=f"{last_act.get('tool')}: {err}",
                    epoch_id=self.epoch_id,
                    elapsed_s=elapsed_s,
                    context_dhash=features.playfield_dhash,
                    mini_clip=mini_clip,
                )
        elif is_reload:
            failure_event = FailureEvent(
                kind="HARNESS_RELOAD",
                reason="page navigated off-game or browser relaunched",
                epoch_id=self.epoch_id,
                elapsed_s=elapsed_s,
                context_dhash=features.playfield_dhash,
                mini_clip=mini_clip,
            )
        elif returned_to_menu and (self.turn - self._last_failure_turn) >= 3:
            failure_event = FailureEvent(
                kind="MENU_RETURN",
                reason="screen returned to title/death state after active play",
                epoch_id=self.epoch_id,
                elapsed_s=elapsed_s,
                context_dhash=features.playfield_dhash,
                mini_clip=mini_clip,
            )
        elif (
            self._micro_stuck_streak >= self.config.micro_stuck_ticks
            and (self.turn - self._last_failure_turn) >= self.config.micro_stuck_ticks
        ):
            failure_event = FailureEvent(
                kind="MICRO_STUCK",
                reason=f"near-zero pixel delta ({pixel_delta:.4f}) for {self._micro_stuck_streak} ticks",
                epoch_id=self.epoch_id,
                elapsed_s=elapsed_s,
                context_dhash=features.playfield_dhash,
                mini_clip=mini_clip,
            )
        elif (
            macro_loop_count >= self.config.macro_loop_revisits
            and (self.turn - self._last_failure_turn) >= 8
        ):
            failure_event = FailureEvent(
                kind="MACRO_LOOP",
                reason=f"visited perceptual hash bucket {macro_loop_count}x over {span_s:.1f}s with 0 HUD progress",
                epoch_id=self.epoch_id,
                elapsed_s=elapsed_s,
                context_dhash=features.playfield_dhash,
                mini_clip=mini_clip,
            )

        if failure_event is not None:
            self._last_failure_turn = self.turn

        return GuardrailReport(
            epoch_id=self.epoch_id,
            epoch_changed=epoch_changed,
            epoch_reason=epoch_reason,
            is_new_game=is_new_game,
            is_reload=is_reload,
            pixel_delta=pixel_delta,
            hud_delta=hud_delta,
            hud_progress_total=self._hud_progress_total,
            micro_stuck_streak=self._micro_stuck_streak,
            macro_loop_count=macro_loop_count,
            in_start_or_menu=in_start_or_menu,
            turn=self.turn,
            restarts=self.restarts,
            failure_event=failure_event,
        )


# ===========================================================================
# MODULE: scratchpad.py
# ===========================================================================

@dataclass(slots=True)
class FailureRule:
    """One causal rule distilled from a before-and-after failure mini-clip."""

    rule_key: str
    cause: str
    avoid_key: str | None = None
    avoid_xy: tuple[float, float, float] | None = None  # (norm_x, norm_y, radius)
    fix_action: dict[str, Any] | None = None            # one-shot recovery action suggestion
    context_dhash: int | None = None                    # None = applies globally in this game
    strike_count: int = 1
    updated_elapsed_s: float = 0.0
    ttl_s: float = 150.0
    fix_consumed: bool = False

    def is_expired(self, now_elapsed_s: float) -> bool:
        # Handle clock resets defensively
        if now_elapsed_s < self.updated_elapsed_s - 1.0:
            return True
        return (now_elapsed_s - self.updated_elapsed_s) > self.ttl_s

    def matches_context(self, current_dhash: int, radius: int = 8) -> bool:
        if self.context_dhash is None:
            return True
        return hamming64(self.context_dhash, current_dhash) <= radius


class BoundedFailureScratchpad:
    """Thread-safe bounded scratchpad shared by Async Failure Critic and System 1."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._rules: dict[str, FailureRule] = {}

    def reset(self) -> None:
        with self._lock:
            self._rules.clear()

    def prune_expired(self, now_elapsed_s: float) -> None:
        with self._lock:
            expired = [k for k, r in self._rules.items() if r.is_expired(now_elapsed_s)]
            for k in expired:
                del self._rules[k]

    def upsert_rule(
        self,
        rule_key: str,
        cause: str,
        now_elapsed_s: float,
        *,
        avoid_key: str | None = None,
        avoid_xy: tuple[float, float, float] | None = None,
        fix_action: dict[str, Any] | None = None,
        context_dhash: int | None = None,
        immediate_hard: bool = False,
        ttl_s: float | None = None,
    ) -> FailureRule:
        """Insert a new failure hypothesis or escalate an existing rule's strike count."""
        effective_ttl = self.config.scratchpad_ttl_s if ttl_s is None else float(ttl_s)
        with self._lock:
            self.prune_expired(now_elapsed_s)
            existing = self._rules.get(rule_key)
            if existing is not None:
                existing.strike_count += 1
                if immediate_hard:
                    existing.strike_count = max(existing.strike_count, self.config.hard_guardrail_strikes)
                existing.cause = cause[:160]
                existing.updated_elapsed_s = now_elapsed_s
                existing.ttl_s = effective_ttl
                if avoid_key is not None:
                    existing.avoid_key = avoid_key
                if avoid_xy is not None:
                    existing.avoid_xy = avoid_xy
                if fix_action is not None:
                    existing.fix_action = dict(fix_action)
                    existing.fix_consumed = False
                return existing

            # Evict lowest-priority rule if at capacity
            if len(self._rules) >= self.config.scratchpad_max_rules:
                victim_key = min(
                    self._rules,
                    key=lambda k: (self._rules[k].strike_count, self._rules[k].updated_elapsed_s),
                )
                del self._rules[victim_key]

            strikes = self.config.hard_guardrail_strikes if immediate_hard else 1
            rule = FailureRule(
                rule_key=rule_key[:80],
                cause=cause[:160],
                avoid_key=avoid_key,
                avoid_xy=avoid_xy,
                fix_action=dict(fix_action) if fix_action else None,
                context_dhash=context_dhash,
                strike_count=strikes,
                updated_elapsed_s=now_elapsed_s,
                ttl_s=effective_ttl,
                fix_consumed=False,
            )
            self._rules[rule_key[:80]] = rule
            return rule

    def key_penalty(self, key: str, current_dhash: int, now_elapsed_s: float) -> tuple[bool, float]:
        """Return (is_hard_blocked, soft_score_penalty) for `key` in the current visual context."""
        hard_threshold = self.config.hard_guardrail_strikes
        hard_blocked = False
        penalty = 0.0
        with self._lock:
            self.prune_expired(now_elapsed_s)
            for rule in self._rules.values():
                if rule.avoid_key and rule.avoid_key == key and rule.matches_context(current_dhash):
                    if rule.strike_count >= hard_threshold:
                        hard_blocked = True
                        penalty += 1.0
                    else:
                        penalty += 0.35
        return hard_blocked, penalty

    def is_point_blocked(self, nx: float, ny: float, current_dhash: int, now_elapsed_s: float) -> bool:
        """Check whether normalized coordinate (nx, ny) hits a hard-guarded spatial zone."""
        hard_threshold = self.config.hard_guardrail_strikes
        with self._lock:
            self.prune_expired(now_elapsed_s)
            for rule in self._rules.values():
                if (
                    rule.avoid_xy is not None
                    and rule.strike_count >= hard_threshold
                    and rule.matches_context(current_dhash)
                ):
                    rx, ry, rad = rule.avoid_xy
                    if (nx - rx) ** 2 + (ny - ry) ** 2 <= rad ** 2:
                        return True
        return False

    def pop_pending_fix(self, current_dhash: int, now_elapsed_s: float) -> dict[str, Any] | None:
        """Consume and return the highest-strike unconsumed fix_action matching this context."""
        with self._lock:
            self.prune_expired(now_elapsed_s)
            candidates = [
                r
                for r in self._rules.values()
                if r.fix_action is not None and not r.fix_consumed and r.matches_context(current_dhash, radius=10)
            ]
            if not candidates:
                return None
            best = max(candidates, key=lambda r: (r.strike_count, r.updated_elapsed_s))
            best.fix_consumed = True
            return dict(best.fix_action) if best.fix_action else None

    def snapshot_summary(self, now_elapsed_s: float) -> list[dict[str, Any]]:
        """Compact JSON-safe list of active rules for System 2 prompts and telemetry."""
        hard_threshold = self.config.hard_guardrail_strikes
        with self._lock:
            self.prune_expired(now_elapsed_s)
            out: list[dict[str, Any]] = []
            for r in sorted(
                self._rules.values(),
                key=lambda item: (-item.strike_count, -item.updated_elapsed_s),
            ):
                out.append(
                    {
                        "key": r.rule_key,
                        "cause": r.cause,
                        "avoid_key": r.avoid_key,
                        "strikes": int(r.strike_count),
                        "status": "hard_guardrail" if r.strike_count >= hard_threshold else "hypothesis",
                        "ttl_left_s": round(max(0.0, r.ttl_s - (now_elapsed_s - r.updated_elapsed_s)), 1),
                    }
                )
            return out

    def __len__(self) -> int:
        with self._lock:
            return len(self._rules)


# ===========================================================================
# MODULE: system1.py
# ===========================================================================

@dataclass(slots=True)
class EpochStampedSubgoal:
    """Asynchronous high-level directive produced by System 2 and consumed by System 1."""

    epoch_id: int
    mode: str = "ACTIVE_PLAY"               # "OPEN_OR_RESTART" | "ACTIVE_PLAY" | "ESCAPE_LOOP" | "CLICK_UI"
    archetype_override: str | None = None
    target_xy: tuple[float, float] | None = None
    preferred_keys: tuple[str, ...] = ()
    avoid_keys: tuple[str, ...] = ()
    hotkey_to_press: str | None = None
    rationale: str = ""
    backend_source: str = "init"


def sanitize_json_value(val: Any) -> Any:
    """Recursively convert NumPy scalars/tuples into plain JSON-serializable Python types."""
    if val is None or type(val) in (str, int, bool):
        return val
    if type(val) is float:
        return val if math.isfinite(val) else 0.0
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        f = float(val)
        return f if math.isfinite(f) else 0.0
    if isinstance(val, dict):
        return {str(k): sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [sanitize_json_value(item) for item in val]
    return str(val)


def compute_color_mask(rgb: np.ndarray, color_name: str) -> np.ndarray:
    """Fast vectorized RGB color mask on (H, W, 3) uint8 thumbnail."""
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    if color_name == "green":
        return (g > 110) & (g - r > 28) & (g - b > 28)
    if color_name == "orange":
        return (r > 180) & (g > 75) & (g < 195) & (b < 90) & (r - g > 25)
    if color_name == "red":
        return (r > 155) & (r - g > 55) & (r - b > 55)
    if color_name == "blue":
        return (b > 140) & (b - r > 45) & (b >= g - 15)
    if color_name == "cyan":
        return (g > 140) & (b > 140) & (g - r > 45) & (b - r > 45)
    if color_name in ("yellow", "gold"):
        return (r > 175) & (g > 155) & (b < 100)
    if color_name == "purple":
        return (r > 110) & (b > 120) & (r - g > 35) & (b - g > 35)
    if color_name == "pink":
        return (r > 185) & (b > 130) & (r - g > 45)
    if color_name == "white":
        return (r > 215) & (g > 215) & (b > 215)
    return np.zeros(r.shape, dtype=bool)


def mask_blobs(
    mask: np.ndarray,
    roi_bounds: tuple[int, int, int, int] | None = None,
) -> list[tuple[float, float, int]]:
    """Coarse 16x10 grid clustering of boolean mask pixels -> [(norm_x, norm_y, pixel_count)]."""
    h, w = mask.shape
    work = mask
    if roi_bounds is not None:
        x0, y0, x1, y1 = roi_bounds
        clipped = np.zeros_like(mask)
        clipped[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
        work = clipped

    total = int(np.count_nonzero(work))
    if total == 0:
        return []

    # Partition into 10x16 cells for sub-millisecond multi-object localization
    gh, gw = 10, 16
    ch, cw = max(1, h // gh), max(1, w // gw)
    blobs: list[tuple[float, float, int]] = []
    ys_idx, xs_idx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")

    for gy in range(gh):
        sy0, sy1 = gy * ch, h if gy == gh - 1 else (gy + 1) * ch
        for gx in range(gw):
            sx0, sx1 = gx * cw, w if gx == gw - 1 else (gx + 1) * cw
            cell = work[sy0:sy1, sx0:sx1]
            cnt = int(np.count_nonzero(cell))
            if cnt >= 2:
                mx = float(xs_idx[sy0:sy1, sx0:sx1][cell].mean()) / w
                my = float(ys_idx[sy0:sy1, sx0:sx1][cell].mean()) / h
                blobs.append((mx, my, cnt))

    blobs.sort(key=lambda b: b[2], reverse=True)
    return blobs


class System1Executor:
    """Fast Reactive Executor owning the 200 ms action loop (<50 ms CPU)."""

    def __init__(self, config: AgentConfig, scratchpad: BoundedFailureScratchpad) -> None:
        self.config = config
        self.scratchpad = scratchpad

        # Per-episode fast-path state
        self._menu_attempt: int = 0
        self._explore_step: int = 0
        self._hotkey_idx: int = 0
        self._est_player_xy: tuple[float, float] = (0.5, 0.72)

        # Turn-based directional wall-bump cache: bucket_dhash -> set of zero-delta keys
        self._wall_bumps: dict[int, set[str]] = {}
        self._prev_grid_move: tuple[int, str] | None = None

        # Telemetry counters
        self.dropped_stale_plans: int = 0
        self.preemptions: int = 0

    def reset_for_new_game(self) -> None:
        self._menu_attempt = 0
        self._explore_step = 0
        self._hotkey_idx = 0
        self._est_player_xy = (0.5, 0.72)
        self._wall_bumps.clear()
        self._prev_grid_move = None

    def _clamp_xy(self, nx: float, ny: float, width: int, height: int, margin_frac: float = 0.04) -> tuple[int, int]:
        nx_c = min(1.0 - margin_frac, max(margin_frac, float(nx)))
        ny_c = min(1.0 - margin_frac, max(margin_frac, float(ny)))
        x = min(width - 1, max(0, int(round(nx_c * (width - 1)))))
        y = min(height - 1, max(0, int(round(ny_c * (height - 1)))))
        return x, y

    def _validated_action(
        self,
        tool: str,
        params: dict[str, Any],
        width: int,
        height: int,
        meta: dict[str, Any] | None = None,
    ) -> Action:
        """Guarantee schema compliance via gga.protocol.validate(); fall back cleanly if invalid."""
        clean_params = sanitize_json_value(params)
        clean_meta = sanitize_json_value(meta or {})
        try:
            checked = validate(tool, clean_params, width, height)
            return Action(str(tool), sanitize_json_value(checked), clean_meta)
        except Exception as exc:
            clean_meta["validation_fallback"] = str(exc)[:120]
            return Action("skip", {}, clean_meta)

    def _playfield_roi(self, features: FrameFeatures, profile: ControlProfile) -> tuple[int, int, int, int]:
        th, tw = features.thumb_gray.shape
        if profile.centered_square_playfield and features.width > 0 and features.height > 0:
            # Central square canvas (e.g. 512x512 inside 640x640 -> ~10% margin)
            x0, x1 = int(tw * 0.10), int(tw * 0.90)
            y0, y1 = int(th * 0.10), int(th * 0.90)
            return x0, y0, x1, y1
        margin_x = 0.10 if profile.avoid_window_edges else 0.04
        margin_y = 0.10 if profile.avoid_window_edges else 0.06
        return int(tw * margin_x), int(th * margin_y), int(tw * (1.0 - margin_x)), int(th * (1.0 - margin_y))

    def _detect_immediate_hazard(
        self,
        features: FrameFeatures,
        profile: ControlProfile,
    ) -> tuple[bool, float, float]:
        """Check ROI around estimated player position for imminent hazard blobs (<1.5 ms)."""
        px, py = self._est_player_xy
        rad = self.config.hazard_preempt_radius_frac
        roi = self._playfield_roi(features, profile)

        for cname in profile.avoid_colors:
            mask = compute_color_mask(features.thumb_rgb, cname)
            for bx, by, _ in mask_blobs(mask, roi):
                # Focus on hazards approaching or overlapping player radius
                if abs(bx - px) <= rad and (py - rad * 1.6) <= by <= (py + rad * 0.9):
                    return True, bx, by

        # Generic motion-based proximity check for reflex/shooter games without named avoid_colors
        if not profile.avoid_colors and features.intra_motion is not None:
            th, tw = features.intra_motion.shape
            x0 = max(0, int((px - rad) * tw))
            x1 = min(tw, int((px + rad) * tw))
            y0 = max(0, int((py - rad) * th))
            y1 = min(th, int((py + rad) * th))
            patch = features.intra_motion[y0:y1, x0:x1]
            if patch.size > 0 and float(np.mean(patch > 0.14)) > 0.22:
                # High unexpected motion spike inside player bounding box
                cy = (y0 + y1) / (2.0 * th)
                cx = (x0 + x1) / (2.0 * tw)
                return True, cx, cy

        return False, 0.0, 0.0

    def _resolve_menu_or_restart(
        self,
        obs: Observation,
        features: FrameFeatures,
        profile: ControlProfile,
        report: GuardrailReport,
        is_restart: bool,
    ) -> Action:
        """Execute start or restart triggers (keys or detected UI buttons)."""
        w, h = features.width, features.height
        triggers = list(profile.restart_triggers if is_restart else profile.start_triggers)
        if not triggers:
            triggers = ["click_button", "Space", "Enter"]

        idx = self._menu_attempt % (len(triggers) + max(1, len(features.ui_buttons)))
        self._menu_attempt += 1
        margin = 0.10 if profile.avoid_window_edges else 0.05

        if idx < len(triggers):
            trig = triggers[idx]
        else:
            trig = "click_button"

        if trig == "click_button":
            if features.ui_buttons:
                btn_idx = (self._menu_attempt - 1) % len(features.ui_buttons)
                nx, ny, _ = features.ui_buttons[btn_idx]
                if not self.scratchpad.is_point_blocked(nx, ny, features.playfield_dhash, obs.elapsed_s):
                    x, y = self._clamp_xy(nx, ny, w, h, margin_frac=margin)
                    return self._validated_action("click", {"x": x, "y": y}, w, h, {"s1": "menu_ui_btn"})
            # Fallback to central-lower play button coordinates
            ny_fallback = 0.56 if (self._menu_attempt % 2 == 1) else 0.50
            x, y = self._clamp_xy(0.50, ny_fallback, w, h, margin_frac=margin)
            return self._validated_action("click", {"x": x, "y": y}, w, h, {"s1": "menu_center_click"})

        if trig == "click_center":
            x, y = self._clamp_xy(0.50, 0.50, w, h, margin_frac=margin)
            return self._validated_action("click", {"x": x, "y": y}, w, h, {"s1": "menu_center"})

        key = trig if valid_key(trig) else "Space"
        return self._validated_action("press_key", {"key": key, "hold_ms": 110}, w, h, {"s1": f"menu_key:{key}"})

    def _select_allowed_keys(
        self,
        candidates: tuple[str, ...],
        dhash: int,
        elapsed_s: float,
        subgoal: EpochStampedSubgoal | None,
    ) -> list[tuple[str, float]]:
        """Rank movement/action keys after applying Scratchpad guardrails and System 2 preferences."""
        avoid_s2 = set(subgoal.avoid_keys) if subgoal else set()
        prefer_s2 = set(subgoal.preferred_keys) if subgoal else set()
        scored: list[tuple[str, float]] = []
        for k in candidates:
            if not valid_key(k):
                continue
            hard_blocked, penalty = self.scratchpad.key_penalty(k, dhash, elapsed_s)
            if hard_blocked:
                continue
            score = 1.0 - penalty
            if k in avoid_s2:
                score -= 0.30
            if k in prefer_s2:
                score += 0.35
            scored.append((k, score))
        if not scored:
            # Never leave System 1 completely keyless if every key expired/collided
            scored = [(k, 0.1) for k in candidates if valid_key(k)]
        return scored

    def _act_reflex_steer(
        self,
        obs: Observation,
        features: FrameFeatures,
        profile: ControlProfile,
        report: GuardrailReport,
        subgoal: EpochStampedSubgoal | None,
    ) -> Action:
        """Visuomotor policy for real-time steering, line-following, racing, and dodging."""
        w, h = features.width, features.height
        roi = self._playfield_roi(features, profile)
        up_k, down_k, left_k, right_k = (
            profile.movement_keys
            if len(profile.movement_keys) >= 4
            else ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")
        )

        # Estimate player position: check blue/self blobs or intra_motion in lower-mid playfield
        px, py = self._est_player_xy
        if features.intra_motion is not None:
            th, tw = features.intra_motion.shape
            mot = features.intra_motion.copy()
            # Mask out falling obstacles at very top when localizing player
            mot[: int(th * 0.25), :] *= 0.3
            if float(mot.max()) > 0.08:
                yx = np.argwhere(mot > float(mot.max()) * 0.65)
                if len(yx) > 0:
                    py = 0.65 * py + 0.35 * float(yx[:, 0].mean() / th)
                    px = 0.55 * px + 0.45 * float(yx[:, 1].mean() / tw)
                    self._est_player_xy = (px, py)

        # Compute zero-shot color steering forces if brief mentions stay/avoid/collect colors
        has_color_rules = bool(profile.stay_colors or profile.avoid_colors or profile.collect_colors)
        vx, vy = 0.0, 0.0

        if has_color_rules:
            # 1. Anchor pull toward stay_colors (e.g., green line)
            anchor_x = 0.50
            for cname in profile.stay_colors:
                blobs = mask_blobs(compute_color_mask(features.thumb_rgb, cname), roi)
                if blobs:
                    total_w = sum(b[2] for b in blobs[:4])
                    anchor_x = sum(b[0] * b[2] for b in blobs[:4]) / max(1, total_w)
                    break
            vx += (anchor_x - px) * 1.65
            # Keep comfortable vertical buffer (~68% down screen) for reaction time
            vy += (0.68 - py) * 0.85

            # 2. Strong hazard repulsion from approaching avoid_colors (e.g., orange squares)
            imminent_hazard = False
            for cname in profile.avoid_colors:
                for bx, by, cnt in mask_blobs(compute_color_mask(features.thumb_rgb, cname), roi):
                    # Hazards above or level with player
                    dy = py - by
                    dx = px - bx
                    if -0.10 <= dy <= 0.38 and abs(dx) <= 0.20:
                        imminent_hazard = True
                        # Dodge laterally away from hazard (break symmetry away from wall)
                        escape_dir = 1.0 if (dx > 0.01 or (abs(dx) <= 0.01 and px < 0.52)) else -1.0
                        urgency = (0.40 - max(-0.05, dy)) * 3.8
                        vx += escape_dir * urgency
                        if dy < 0.14:
                            vy += 0.35  # back up slightly if hazard is directly ahead

            # 3. Opportunistic pull toward nearby collect_colors (e.g., blue healing squares) when safe
            if not imminent_hazard:
                for cname in profile.collect_colors:
                    for bx, by, _ in mask_blobs(compute_color_mask(features.thumb_rgb, cname), roi)[:3]:
                        if abs(bx - anchor_x) <= 0.24 and -0.05 <= (py - by) <= 0.32:
                            vx += (bx - px) * 1.25
                            vy += (by - py) * 0.45
                            break

            # Micro-pulse sequence with explicit duration 0 release so player doesn't overshoot line
            chosen_keys: list[str] = []
            if abs(vx) > 0.035:
                chosen_keys.append(right_k if vx > 0 else left_k)
            if abs(vy) > 0.08:
                chosen_keys.append(down_k if vy > 0 else up_k)

            # Update dead-reckoned player estimate
            if right_k in chosen_keys:
                self._est_player_xy = (min(0.85, px + 0.045), py)
            elif left_k in chosen_keys:
                self._est_player_xy = (max(0.15, px - 0.045), py)

            if not chosen_keys:
                # Already aligned on safe track with no imminent hazard -> release held keys cleanly
                if obs.held.get("keys"):
                    return self._validated_action(
                        "sequence",
                        {"steps": [{"keys": [], "duration_ms": 0}]},
                        w,
                        h,
                        {"s1": "reflex_hold_track"},
                    )
                return self._validated_action("wait", {"duration_ms": 80}, w, h, {"s1": "reflex_on_track"})

            pulse_ms = 110 if abs(vx) > 0.18 else 65
            steps = [
                {"keys": chosen_keys[:2], "duration_ms": pulse_ms},
                {"keys": [], "duration_ms": 0},
            ]
            return self._validated_action("sequence", {"steps": steps}, w, h, {"s1": "reflex_color_steer"})

        # Generic continuous reflex policy (platformer / racer without color brief)
        allowed = dict(
            self._select_allowed_keys(profile.movement_keys, features.playfield_dhash, obs.elapsed_s, subgoal)
        )
        self._explore_step += 1
        if subgoal and subgoal.mode == "ESCAPE_LOOP":
            primary = left_k if (self._explore_step % 2 == 0) else up_k
        elif subgoal and subgoal.preferred_keys:
            primary = next((k for k in subgoal.preferred_keys if k in allowed), right_k)
        else:
            # Cycle forward + periodic jump/up pulse
            primary = right_k if right_k in allowed else next(iter(allowed), "ArrowRight")

        steps = [{"keys": [primary], "duration_ms": 150}]
        if (self._explore_step % 4 == 0) and up_k in allowed and up_k != primary:
            steps.append({"keys": [primary, up_k], "duration_ms": 100})
        return self._validated_action("sequence", {"steps": steps}, w, h, {"s1": "reflex_generic"})

    def _act_twin_stick_shooter(
        self,
        obs: Observation,
        features: FrameFeatures,
        profile: ControlProfile,
        report: GuardrailReport,
        subgoal: EpochStampedSubgoal | None,
    ) -> Action:
        """Visuomotor policy for 2D shooters requiring WASD/Arrows flight + mouse aim + hold fire."""
        w, h = features.width, features.height
        up_k, down_k, left_k, right_k = (
            profile.movement_keys
            if len(profile.movement_keys) >= 4
            else ("w", "s", "a", "d")
        )
        self._explore_step += 1

        # Locate salient moving or bright non-center target blobs to aim at
        aim_nx, aim_ny = 0.55, 0.38
        if subgoal and subgoal.target_xy is not None:
            aim_nx, aim_ny = subgoal.target_xy

        th, tw = features.thumb_gray.shape
        score_map = features.thumb_gray.copy()
        if features.intra_motion is not None:
            score_map = score_map * 0.4 + features.intra_motion * 1.8
        # Suppress top HUD bar and exact player center (0.45..0.55, 0.45..0.55)
        score_map[: int(th * 0.11), :] = 0.0
        score_map[int(th * 0.44) : int(th * 0.56), int(tw * 0.44) : int(tw * 0.56)] *= 0.2

        flat_idx = int(np.argmax(score_map))
        ty, tx = divmod(flat_idx, tw)
        if float(score_map[ty, tx]) > 0.12:
            aim_nx = float(tx) / tw
            aim_ny = float(ty) / th

        ax, ay = self._clamp_xy(aim_nx, aim_ny, w, h, margin_frac=0.07)
        # Second sweep point slightly leading the target for continuous laser spread
        lead_angle = (self._explore_step * 0.65) % (2.0 * math.pi)
        ax2, ay2 = self._clamp_xy(
            aim_nx + 0.06 * math.cos(lead_angle),
            aim_ny + 0.06 * math.sin(lead_angle),
            w,
            h,
            margin_frac=0.07,
        )

        # Strafe orbit perpendicular to aim vector while avoiding stuck edges
        dx, dy = aim_nx - 0.5, aim_ny - 0.5
        move_keys: list[str] = []
        if math.hypot(dx, dy) < 0.22:
            # Too close -> evade opposite direction
            move_keys.append(left_k if dx > 0 else right_k)
            move_keys.append(up_k if dy > 0 else down_k)
        else:
            # Orbit/advance smoothly
            orbit_phase = self._explore_step % 8
            if orbit_phase in (0, 1, 2):
                move_keys = [up_k, right_k]
            elif orbit_phase in (3, 4):
                move_keys = [right_k, down_k]
            elif orbit_phase in (5, 6):
                move_keys = [down_k, left_k]
            else:
                move_keys = [left_k, up_k]

        allowed = {
            k
            for k, _ in self._select_allowed_keys(
                tuple(move_keys), features.playfield_dhash, obs.elapsed_s, subgoal
            )
        }
        active_keys = [k for k in move_keys if k in allowed] or [up_k]
        btns = ["left"] if profile.hold_left_fire else []

        # Short 3-step sequence (~240 ms) keeps left-mouse firing & ship thrusters active while thinking
        steps: list[dict[str, Any]] = [
            {"keys": active_keys[:2], "buttons": btns, "x": ax, "y": ay, "duration_ms": 90},
            {"keys": active_keys[:1], "buttons": btns, "x": ax2, "y": ay2, "duration_ms": 90},
            {"keys": [], "buttons": btns, "x": ax2, "y": ay2, "duration_ms": 60},
        ]
        return self._validated_action("sequence", {"steps": steps}, w, h, {"s1": "twin_stick_combat"})

    def _act_turn_based_grid(
        self,
        obs: Observation,
        features: FrameFeatures,
        profile: ControlProfile,
        report: GuardrailReport,
        subgoal: EpochStampedSubgoal | None,
    ) -> Action:
        """Discrete turn-based grid policy with animation-settle wait and wall-bump pruning."""
        w, h = features.width, features.height
        dhash = features.playfield_dhash

        # Wait for step animation to finish if brief warned presses during animation are ignored
        if (
            profile.wait_for_animation
            and features.intra_motion is not None
            and float(features.intra_motion.mean()) > 0.022
        ):
            return self._validated_action("wait", {"duration_ms": 90}, w, h, {"s1": "grid_wait_anim"})

        # Record wall bump if previous grid press produced near-zero playfield delta
        if self._prev_grid_move is not None:
            prev_hash, prev_key = self._prev_grid_move
            if report.turn > 2 and report.pixel_delta < 0.0035 and hamming64(prev_hash, dhash) <= 2:
                bucket = self._find_wall_bucket(prev_hash)
                self._wall_bumps.setdefault(bucket, set()).add(prev_key)

        bucket = self._find_wall_bucket(dhash)
        bumped = self._wall_bumps.get(bucket, set())

        # If all 4 directions bumped (e.g. battery hit 0 / run ended text on screen), trigger restart key!
        dirs = (
            profile.movement_keys
            if len(profile.movement_keys) >= 4
            else ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")
        )
        if len(bumped) >= len(dirs):
            self._wall_bumps.pop(bucket, None)
            self._prev_grid_move = None
            return self._resolve_menu_or_restart(obs, features, profile, report, is_restart=True)

        # Score each cardinal direction by high-saturation item/stairs saliency + novelty
        rgb = features.thumb_rgb.astype(np.float32)
        sat = (rgb.max(axis=2) - rgb.min(axis=2)) / 255.0
        th, tw = sat.shape
        cy, cx = th // 2, tw // 2

        up_k, down_k, left_k, right_k = dirs[:4]
        quad_scores = {
            up_k: float(sat[int(th * 0.12) : cy, int(tw * 0.20) : int(tw * 0.80)].mean()),
            down_k: float(sat[cy : int(th * 0.88), int(tw * 0.20) : int(tw * 0.80)].mean()),
            left_k: float(sat[int(th * 0.15) : int(th * 0.85), int(tw * 0.12) : cx].mean()),
            right_k: float(sat[int(th * 0.15) : int(th * 0.85), cx : int(tw * 0.88)].mean()),
        }

        ranked = self._select_allowed_keys(dirs[:4], dhash, obs.elapsed_s, subgoal)
        self._explore_step += 1
        opposite = {up_k: down_k, down_k: up_k, left_k: right_k, right_k: left_k}
        last_key = self._prev_grid_move[1] if self._prev_grid_move else None

        best_key = dirs[self._explore_step % len(dirs)]
        best_val = -1e9
        for idx, (k, base_sc) in enumerate(ranked):
            if k in bumped:
                continue
            val = base_sc + quad_scores.get(k, 0.0) * 1.4
            # Avoid immediate 180-degree backtracking unless forced
            if last_key and opposite.get(last_key) == k and report.macro_loop_count < 2:
                val -= 0.28
            # Deterministic exploration tie-breaker
            val += 0.06 * math.sin(self._explore_step * 1.3 + idx * 1.7)
            if val > best_val:
                best_val = val
                best_key = k

        self._prev_grid_move = (dhash, best_key)
        return self._validated_action("press_key", {"key": best_key, "hold_ms": 80}, w, h, {"s1": f"grid:{best_key}"})

    def _find_wall_bucket(self, dhash: int) -> int:
        for existing in self._wall_bumps:
            if hamming64(existing, dhash) <= 2:
                return existing
        return dhash

    def _act_pointer_strategy(
        self,
        obs: Observation,
        features: FrameFeatures,
        profile: ControlProfile,
        report: GuardrailReport,
        subgoal: EpochStampedSubgoal | None,
    ) -> Action:
        """Pointer + hotkey policy for RTS, base-defense, digging, and management games."""
        w, h = features.width, features.height
        margin = 0.11 if profile.avoid_window_edges else 0.06
        self._explore_step += 1

        # Locate high-gradient frontier tiles (boundary between open cavern & diggable blocks / build spots)
        gray = features.thumb_gray
        th, tw = gray.shape
        x0, y0, x1, y1 = self._playfield_roi(features, profile)
        gx = np.abs(gray[:, 1:] - gray[:, :-1])
        gy = np.abs(gray[1:, :] - gray[:-1, :])
        frontier = gx[:-1, :] + gy[:, :-1]

        mask = np.zeros_like(frontier)
        mask[y0 : min(y1, mask.shape[0]), x0 : min(x1, mask.shape[1])] = frontier[
            y0 : min(y1, mask.shape[0]), x0 : min(x1, mask.shape[1])
        ]

        # Cycle across top frontier sectors so we dig, expand, and build around the base
        phase = self._explore_step % 5
        if subgoal and subgoal.target_xy is not None and phase == 0:
            nx, ny = subgoal.target_xy
        else:
            # Sample deterministic spiral/grid offsets around center-west/east frontier
            angle = self._explore_step * 0.85
            radius = 0.10 + 0.18 * ((self._explore_step % 7) / 6.0)
            nx = 0.48 + radius * math.cos(angle)
            ny = 0.50 + radius * 0.75 * math.sin(angle)

            # Snap toward local frontier peak inside a search window
            wx0 = max(x0, int((nx - 0.10) * tw))
            wx1 = min(min(x1, mask.shape[1]), int((nx + 0.10) * tw))
            wy0 = max(y0, int((ny - 0.10) * th))
            wy1 = min(min(y1, mask.shape[0]), int((ny + 0.10) * th))
            win = mask[wy0:wy1, wx0:wx1]
            if win.size > 0 and float(win.max()) > 0.08:
                py_rel, px_rel = divmod(int(np.argmax(win)), win.shape[1])
                nx = (wx0 + px_rel) / tw
                ny = (wy0 + py_rel) / th

        px, py = self._clamp_xy(nx, ny, w, h, margin_frac=margin)

        # Every 3rd step, hover a build spot and trigger one of the parsed build hotkeys (e.g. Q, W, E, R)
        if profile.action_hotkeys and phase in (2, 4):
            hk = (
                subgoal.hotkey_to_press
                if (subgoal and subgoal.hotkey_to_press in profile.action_hotkeys)
                else profile.action_hotkeys[self._hotkey_idx % len(profile.action_hotkeys)]
            )
            self._hotkey_idx += 1
            if valid_key(hk):
                steps = [
                    {"keys": [], "x": px, "y": py, "duration_ms": 60},
                    {"keys": [hk], "x": px, "y": py, "duration_ms": 80},
                    {"keys": [], "x": px, "y": py, "duration_ms": 0},
                ]
                return self._validated_action(
                    "sequence", {"steps": steps}, w, h, {"s1": f"strategy_build:{hk}"}
                )

        # Otherwise left-click to dig / select / interact
        return self._validated_action("click", {"x": px, "y": py, "button": "left"}, w, h, {"s1": "strategy_dig_click"})

    def _act_hybrid_explorer(
        self,
        obs: Observation,
        features: FrameFeatures,
        profile: ControlProfile,
        report: GuardrailReport,
        subgoal: EpochStampedSubgoal | None,
    ) -> Action:
        """Universal fallback combining keyboard probes and salient UI clicks for unknown mechanics."""
        w, h = features.width, features.height
        self._explore_step += 1

        if subgoal and subgoal.mode == "CLICK_UI" and subgoal.target_xy is not None:
            x, y = self._clamp_xy(subgoal.target_xy[0], subgoal.target_xy[1], w, h, margin_frac=0.06)
            return self._validated_action("click", {"x": x, "y": y}, w, h, {"s1": "hybrid_s2_click"})

        if self._explore_step % 5 == 0 and features.ui_buttons:
            bx, by, _ = features.ui_buttons[(self._explore_step // 5) % len(features.ui_buttons)]
            if not self.scratchpad.is_point_blocked(bx, by, features.playfield_dhash, obs.elapsed_s):
                x, y = self._clamp_xy(bx, by, w, h, margin_frac=0.06)
                return self._validated_action("click", {"x": x, "y": y}, w, h, {"s1": "hybrid_ui_probe"})

        ranked = self._select_allowed_keys(
            profile.movement_keys + ("Space",), features.playfield_dhash, obs.elapsed_s, subgoal
        )
        chosen = ranked[self._explore_step % len(ranked)][0]
        return self._validated_action(
            "press_key", {"key": chosen, "hold_ms": 140}, w, h, {"s1": f"hybrid_key:{chosen}"}
        )

    def act(
        self,
        obs: Observation,
        tools: list[ToolSpec],
        features: FrameFeatures,
        profile: ControlProfile,
        report: GuardrailReport,
        latest_subgoal: EpochStampedSubgoal | None,
    ) -> Action:
        """Main <50 ms System 1 entry point enforcing Single Key-Owner & Epoch Guardrails."""
        if report.is_new_game:
            self.reset_for_new_game()

        w, h = features.width, features.height

        # FMEA-1: Epoch-guarded validation of System 2 plans (drop stale Ghost Commands)
        valid_subgoal: EpochStampedSubgoal | None = None
        if latest_subgoal is not None:
            if latest_subgoal.epoch_id == report.epoch_id:
                valid_subgoal = latest_subgoal
            else:
                self.dropped_stale_plans += 1

        # 1. Check if Async Failure Critic posted a high-priority one-shot recovery fix
        pending_fix = self.scratchpad.pop_pending_fix(features.playfield_dhash, obs.elapsed_s)
        if pending_fix is not None and "tool" in pending_fix:
            return self._validated_action(
                str(pending_fix["tool"]),
                dict(pending_fix.get("params") or {}),
                w,
                h,
                {"s1": "critic_fix"},
            )

        # 2. ADR-04 / FMEA-3: Preemption check if a short sequence is currently running
        hazard_near, _, _ = self._detect_immediate_hazard(features, profile)
        if obs.program_left_s > 0.05:
            must_preempt = (
                report.epoch_changed
                or report.failure_event is not None
                or hazard_near
                or report.in_start_or_menu
            )
            if must_preempt:
                self.preemptions += 1
            else:
                return Action("skip", {}, {"s1": "continue_seq"})

        # 3. Start / Restart / Menu resolution
        if (
            report.in_start_or_menu
            or (report.is_reload and report.restarts <= self.config.max_restarts_per_episode)
            or (report.failure_event is not None and report.failure_event.kind in ("MENU_RETURN", "MICRO_STUCK"))
            or (valid_subgoal is not None and valid_subgoal.mode == "OPEN_OR_RESTART")
        ):
            is_restart = report.turn > 3 or report.is_reload or (
                report.failure_event is not None and report.failure_event.kind == "MENU_RETURN"
            )
            return self._resolve_menu_or_restart(obs, features, profile, report, is_restart=is_restart)

        # 4. Route to generalist visuomotor micro-policy
        archetype = (
            valid_subgoal.archetype_override
            if (valid_subgoal and valid_subgoal.archetype_override)
            else profile.archetype
        )
        if archetype == "TURN_BASED_GRID":
            return self._act_turn_based_grid(obs, features, profile, report, valid_subgoal)
        if archetype == "TWIN_STICK_SHOOTER":
            return self._act_twin_stick_shooter(obs, features, profile, report, valid_subgoal)
        if archetype == "POINTER_STRATEGY":
            return self._act_pointer_strategy(obs, features, profile, report, valid_subgoal)
        if archetype == "REFLEX_STEER":
            return self._act_reflex_steer(obs, features, profile, report, valid_subgoal)
        return self._act_hybrid_explorer(obs, features, profile, report, valid_subgoal)


# ===========================================================================
# MODULE: slow_path.py
# ===========================================================================

@dataclass(slots=True)
class System2PlanJob:
    """Snapshot submitted to System 2 Planner without blocking Agent.step()."""

    game_index: int
    epoch_id: int
    elapsed_s: float
    viewport_w: int
    viewport_h: int
    in_start_or_menu: bool
    macro_loop_count: int
    hud_progress_total: int
    ui_buttons: list[tuple[float, float, float]]
    profile: ControlProfile
    mini_clip: list[TickRecord]
    active_rules: list[dict[str, Any]]


@dataclass(slots=True)
class FailureCriticJob:
    """Causal before-and-after failure snapshot submitted to Async Failure Critic."""

    game_index: int
    epoch_id: int
    viewport_w: int
    viewport_h: int
    profile: ControlProfile
    event: FailureEvent


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse a JSON dict from model text, tolerating thinking blocks, markdown fences, or prose."""
    text = (raw_text or "").strip()
    if not text:
        return None
    # Strip vLLM / Gemma / Qwen thinking blocks (<think>...</think> or <|thought|>...<|thought|>)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"<\|thought\|>.*?<\|thought\|>", "", text, flags=re.DOTALL).strip()

    # Check ```json ... ``` fences (take the last fenced JSON block if multiple exist)
    fenced_matches = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    for candidate in reversed(fenced_matches):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue

    # Scan backwards from each '{' so prose containing '{...}' earlier never corrupts the final JSON object
    decoder = json.JSONDecoder()
    brace_positions = [i for i, ch in enumerate(text) if ch == "{"]
    for pos in reversed(brace_positions):
        try:
            parsed, _ = decoder.raw_decode(text[pos:])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None


class HeuristicCVSlowBackend:
    """Zero-LLM CPU visual planner and causal failure critic (0 GB VRAM)."""

    name = "heuristic_cv"

    def __init__(self, config: AgentConfig) -> None:
        self.config = config

    def plan(self, job: System2PlanJob) -> EpochStampedSubgoal:
        if self.config.simulated_slow_latency_s > 0.0:
            time.sleep(self.config.simulated_slow_latency_s)

        clip = job.mini_clip
        mean_delta = float(np.mean([c.pixel_delta for c in clip])) if clip else 0.0

        # Phase 1 / Menu check: if screen is nearly static and in menu, direct System 1 to UI button
        if job.in_start_or_menu:
            target = (job.ui_buttons[0][0], job.ui_buttons[0][1]) if job.ui_buttons else (0.50, 0.54)
            return EpochStampedSubgoal(
                epoch_id=job.epoch_id,
                mode="OPEN_OR_RESTART",
                target_xy=target,
                rationale="menu_or_static_opening",
                backend_source=self.name,
            )

        # Macro-loop escape planning
        if job.macro_loop_count >= 2:
            # Identify overused movement key in recent clip and steer orthogonally
            used_keys: list[str] = []
            for rec in clip:
                if rec.action_tool == "press_key" and "key" in rec.action_params:
                    used_keys.append(str(rec.action_params["key"]))
                elif rec.action_tool == "sequence":
                    for st in rec.action_params.get("steps") or []:
                        used_keys.extend(str(k) for k in (st.get("keys") or []))
            counts = Counter(used_keys)
            overused = {k for k, _ in counts.most_common(1)}
            preferred = tuple(k for k in job.profile.movement_keys if k not in overused)
            # Pick salient non-center quadrant target
            target = (0.28, 0.36) if (int(job.elapsed_s) % 2 == 0) else (0.72, 0.64)
            return EpochStampedSubgoal(
                epoch_id=job.epoch_id,
                mode="ESCAPE_LOOP",
                target_xy=target,
                preferred_keys=preferred[:2],
                avoid_keys=tuple(overused),
                rationale=f"escape_macro_loop({job.macro_loop_count})",
                backend_source=self.name,
            )

        # Active gameplay: locate highest motion/contrast region across t-3..t clip
        target_xy: tuple[float, float] | None = None
        if len(clip) >= 2:
            first_rgb = clip[0].thumb_rgb.astype(np.float32)
            last_rgb = clip[-1].thumb_rgb.astype(np.float32)
            diff = np.mean(np.abs(last_rgb - first_rgb), axis=2) / 255.0
            sat = (last_rgb.max(axis=2) - last_rgb.min(axis=2)) / 255.0
            saliency = diff * 1.5 + sat * 0.5
            th, tw = saliency.shape
            # Mask top/bottom HUD strips
            saliency[: int(th * 0.12), :] = 0.0
            saliency[int(th * 0.88) :, :] = 0.0
            idx = int(np.argmax(saliency))
            sy, sx = divmod(idx, tw)
            if float(saliency[sy, sx]) > 0.08:
                target_xy = (float(sx) / tw, float(sy) / th)

        hotkey = None
        if job.profile.action_hotkeys:
            hk_idx = int(job.elapsed_s // 2.5) % len(job.profile.action_hotkeys)
            hotkey = job.profile.action_hotkeys[hk_idx]

        return EpochStampedSubgoal(
            epoch_id=job.epoch_id,
            mode="ACTIVE_PLAY",
            target_xy=target_xy,
            hotkey_to_press=hotkey,
            rationale="cv_saliency_subgoal",
            backend_source=self.name,
        )

    def critique(self, job: FailureCriticJob, scratchpad: BoundedFailureScratchpad) -> dict[str, Any] | None:
        if self.config.simulated_slow_latency_s > 0.0:
            time.sleep(self.config.simulated_slow_latency_s)

        ev = job.event
        clip = ev.mini_clip
        w, h = max(1, job.viewport_w), max(1, job.viewport_h)

        # Extract the causal action leading into the failure (t-1 or t-2)
        last_rec = clip[-1] if clip else None
        prev_rec = clip[-2] if len(clip) >= 2 else last_rec

        if ev.kind == "ACTION_REFUSED":
            # Immediate hard guardrail on any key that triggered a harness refusal
            bad_key = None
            if last_rec and last_rec.action_tool in ("press_key", "key_down", "key_up"):
                bad_key = str(last_rec.action_params.get("key") or "")
            rule = scratchpad.upsert_rule(
                rule_key=f"refused:{bad_key or ev.reason[:32]}",
                cause=f"Harness refused action ({ev.reason[:80]})",
                now_elapsed_s=ev.elapsed_s,
                avoid_key=bad_key if bad_key else None,
                context_dhash=None,
                immediate_hard=True,
            )
            return {"rule_key": rule.rule_key, "strikes": rule.strike_count}

        if ev.kind == "HARNESS_RELOAD":
            # A click likely hit an external link or navigation button -> hard spatial ban!
            for rec in reversed(clip):
                if rec.action_tool == "click" and "x" in rec.action_params and "y" in rec.action_params:
                    nx = float(rec.action_params["x"]) / w
                    ny = float(rec.action_params["y"]) / h
                    rule = scratchpad.upsert_rule(
                        rule_key=f"offgame_click:{nx:.2f},{ny:.2f}",
                        cause="Click navigated page off-game; banning link region",
                        now_elapsed_s=ev.elapsed_s,
                        avoid_xy=(nx, ny, 0.08),
                        context_dhash=None,
                        immediate_hard=True,
                        ttl_s=600.0,
                    )
                    return {"rule_key": rule.rule_key, "strikes": rule.strike_count}
            return None

        # Determine key used right before death / stuck / loop
        suspect_key: str | None = None
        for rec in (prev_rec, last_rec):
            if rec is None:
                continue
            if rec.action_tool == "press_key" and rec.action_params.get("key"):
                suspect_key = str(rec.action_params["key"])
                break
            if rec.action_tool == "sequence":
                for st in rec.action_params.get("steps") or []:
                    ks = st.get("keys") or []
                    if ks:
                        suspect_key = str(ks[0])
                        break
                if suspect_key:
                    break

        if ev.kind == "MENU_RETURN":
            # Queue restart fix action and record 1-strike hypothesis on preceding key
            restart_trig = job.profile.restart_triggers[0] if job.profile.restart_triggers else "Space"
            fix: dict[str, Any] | None = None
            if restart_trig not in ("click_button", "click_center") and valid_key(restart_trig):
                fix = {"tool": "press_key", "params": {"key": restart_trig, "hold_ms": 110}}
            rule = scratchpad.upsert_rule(
                rule_key=f"death_near:{ev.context_dhash & 0xFFFF:04x}:{suspect_key or 'none'}",
                cause=f"Run ended / returned to menu after {suspect_key or 'action'}",
                now_elapsed_s=ev.elapsed_s,
                avoid_key=suspect_key if (suspect_key and suspect_key not in ("Space", "Enter")) else None,
                fix_action=fix,
                context_dhash=ev.context_dhash,
                immediate_hard=False,  # FMEA-2: 1 strike = hypothesis only!
            )
            return {"rule_key": rule.rule_key, "strikes": rule.strike_count}

        if ev.kind in ("MICRO_STUCK", "MACRO_LOOP"):
            alt_keys = [k for k in job.profile.movement_keys if k != suspect_key and valid_key(k)]
            fix = (
                {"tool": "press_key", "params": {"key": alt_keys[0], "hold_ms": 120}}
                if alt_keys
                else None
            )
            rule = scratchpad.upsert_rule(
                rule_key=f"{ev.kind.lower()}:{ev.context_dhash & 0xFFFF:04x}:{suspect_key or 'idle'}",
                cause=f"{ev.kind}: {ev.reason[:90]}",
                now_elapsed_s=ev.elapsed_s,
                avoid_key=suspect_key,
                fix_action=fix,
                context_dhash=ev.context_dhash,
                immediate_hard=False,
            )
            return {"rule_key": rule.rule_key, "strikes": rule.strike_count}

        return None


class VLLMSlowBackend:
    """Offline OpenAI-compatible vLLM Vision-Language Backend for Kaggle RTX Pro 6000."""

    name = "vllm_offline"

    def __init__(self, config: AgentConfig, model_id: str, fallback: HeuristicCVSlowBackend) -> None:
        self.config = config
        self.model_id = model_id
        self.fallback = fallback
        self._endpoint = f"{config.vllm_base_url.rstrip('/')}/chat/completions"

    def _call_vlm(self, system_prompt: str, user_text: str, jpegs: list[bytes]) -> dict[str, Any] | None:
        content: list[dict[str, Any]] = []
        for raw_jpg in jpegs:
            b64 = base64.b64encode(raw_jpg).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        content.append({"type": "text", "text": user_text})

        payload = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "temperature": 0.1,
            "max_tokens": 512,
        }
        req = urllib.request.Request(
            self._endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.vllm_timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_content = data["choices"][0]["message"]["content"]
            return _extract_json_object(raw_content)
        except Exception:
            return None

    def plan(self, job: System2PlanJob) -> EpochStampedSubgoal:
        frames = [rec.lowres_jpeg for rec in job.mini_clip[-2:] if rec.lowres_jpeg]
        if not frames:
            return self.fallback.plan(job)

        sys_prompt = (
            "You are System 2 of a real-time Generalist Gaming Agent. "
            "Output ONLY compact JSON with keys: "
            '{"mode": "OPEN_OR_RESTART"|"ACTIVE_PLAY"|"ESCAPE_LOOP"|"CLICK_UI", '
            '"target_nx": float 0..1 or null, "target_ny": float 0..1 or null, '
            '"preferred_keys": [str], "avoid_keys": [str], "hotkey": str or null, "rationale": str}.'
        )
        user_prompt = (
            f"Objective: {job.profile.raw_description}\n"
            f"Controls: {job.profile.raw_controls}\n"
            f"Elapsed: {job.elapsed_s:.1f}s | InMenu: {job.in_start_or_menu} | LoopCount: {job.macro_loop_count}\n"
            f"Active Failure Rules: {json.dumps(job.active_rules[:5])}\n"
            "Inspect the recent frames (oldest to newest) and return the next subgoal JSON."
        )
        parsed = self._call_vlm(sys_prompt, user_prompt, frames)
        if not parsed:
            return self.fallback.plan(job)

        mode = str(parsed.get("mode") or "ACTIVE_PLAY")
        if mode not in ("OPEN_OR_RESTART", "ACTIVE_PLAY", "ESCAPE_LOOP", "CLICK_UI"):
            mode = "ACTIVE_PLAY"

        tnx, tny = parsed.get("target_nx"), parsed.get("target_ny")
        target_xy: tuple[float, float] | None = None
        if isinstance(tnx, (int, float)) and isinstance(tny, (int, float)):
            if 0.0 <= float(tnx) <= 1.0 and 0.0 <= float(tny) <= 1.0:
                target_xy = (float(tnx), float(tny))

        pref = tuple(
            normalize_key(str(k)) for k in (parsed.get("preferred_keys") or [])[:4] if isinstance(k, str) and valid_key(k)
        )
        avoid = tuple(
            normalize_key(str(k)) for k in (parsed.get("avoid_keys") or [])[:4] if isinstance(k, str) and valid_key(k)
        )
        hk = parsed.get("hotkey")
        hotkey = normalize_key(str(hk)) if (isinstance(hk, str) and valid_key(hk)) else None

        return EpochStampedSubgoal(
            epoch_id=job.epoch_id,
            mode=mode,
            target_xy=target_xy,
            preferred_keys=pref,
            avoid_keys=avoid,
            hotkey_to_press=hotkey,
            rationale=str(parsed.get("rationale") or "vlm_plan")[:100],
            backend_source=self.name,
        )

    def critique(self, job: FailureCriticJob, scratchpad: BoundedFailureScratchpad) -> dict[str, Any] | None:
        ev = job.event
        # Refused actions & off-game reloads are 100% deterministic -> handle instantaneously on CPU
        if ev.kind in ("ACTION_REFUSED", "HARNESS_RELOAD"):
            return self.fallback.critique(job, scratchpad)

        clip = ev.mini_clip
        # Select up to 3 causal before-and-after frames (t-3, t-1, t)
        selected = [clip[0], clip[-2], clip[-1]] if len(clip) >= 3 else clip
        jpegs = [rec.lowres_jpeg for rec in selected if rec.lowres_jpeg]
        if not jpegs:
            return self.fallback.critique(job, scratchpad)

        actions_trace = [
            {"t": round(r.elapsed_s, 2), "tool": r.action_tool, "params": r.action_params}
            for r in clip
        ]
        sys_prompt = (
            "You are the Async Failure Critic of a Generalist Gaming Agent. "
            "Given before-and-after frames leading to a failure/stuck trigger, output ONLY JSON: "
            '{"cause": str, "avoid_key": str or null, "fix_key": str or null}.'
        )
        user_prompt = (
            f"Objective: {job.profile.raw_description}\n"
            f"Controls: {job.profile.raw_controls}\n"
            f"Trigger: {ev.kind} ({ev.reason})\n"
            f"Recent actions: {json.dumps(actions_trace)}\n"
            "Diagnose the root cause in 1 short line and specify any key to avoid or press to recover."
        )
        parsed = self._call_vlm(sys_prompt, user_prompt, jpegs)
        if not parsed:
            return self.fallback.critique(job, scratchpad)

        avoid_k = parsed.get("avoid_key")
        avoid_key = normalize_key(str(avoid_k)) if (isinstance(avoid_k, str) and valid_key(avoid_k)) else None
        fix_k = parsed.get("fix_key")
        fix_action = (
            {"tool": "press_key", "params": {"key": normalize_key(str(fix_k)), "hold_ms": 110}}
            if (isinstance(fix_k, str) and valid_key(fix_k))
            else None
        )
        cause = str(parsed.get("cause") or ev.reason)[:140]
        rule = scratchpad.upsert_rule(
            rule_key=f"vlm_{ev.kind.lower()}:{ev.context_dhash & 0xFFFF:04x}:{avoid_key or 'ctx'}",
            cause=cause,
            now_elapsed_s=ev.elapsed_s,
            avoid_key=avoid_key,
            fix_action=fix_action,
            context_dhash=ev.context_dhash,
            immediate_hard=False,
        )
        return {"rule_key": rule.rule_key, "strikes": rule.strike_count}


class GemmaAPISlowBackend:
    """Cloud Gemma 4 multimodal backend via Google AI Studio REST API (Local Testing Only).

    Lets a zero-GPU local laptop test the real System 2 + Failure Critic VLM prompts
    against `gemma-4-26b-a4b-it` or `gemma-4-31b-it` before running offline on Kaggle.
    Uses `x-goog-api-key` header so credentials never appear in URLs or logs.
    """

    name = "gemma4_api"

    def __init__(self, config: AgentConfig, fallback: HeuristicCVSlowBackend) -> None:
        self.config = config
        self.model_id = config.gemma_api_model or "gemma-4-26b-a4b-it"
        self.fallback = fallback
        base = config.gemini_api_base.rstrip("/")
        self._endpoint = f"{base}/models/{self.model_id}:generateContent"
        self.last_error: str | None = None

    def call_gemma(self, prompt_text: str, jpegs: list[bytes]) -> dict[str, Any] | None:
        if not self.config.gemini_api_key:
            self.last_error = "missing GEMINI_API_KEY"
            return None

        parts: list[dict[str, Any]] = []
        for raw_jpg in jpegs:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(raw_jpg).decode("ascii"),
                    }
                }
            )
        parts.append({"text": prompt_text})

        gen_config: dict[str, Any] = {
            "temperature": 0.1,
            "maxOutputTokens": 512,
        }
        if self.config.gemma_thinking_level:
            gen_config["thinkingConfig"] = {"thinkingLevel": self.config.gemma_thinking_level}

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_config,
        }
        req = urllib.request.Request(
            self._endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.config.gemini_api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.gemini_timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            candidates = data.get("candidates") or []
            if not candidates:
                self.last_error = "empty candidates"
                return None
            finish_reason = candidates[0].get("finishReason")
            c_parts = (candidates[0].get("content") or {}).get("parts") or []
            # Concatenate non-thought text parts (Gemma 4 includes thought=True parts)
            texts = [str(p.get("text") or "") for p in c_parts if not p.get("thought") and p.get("text")]
            if not texts:
                texts = [str(p.get("text") or "") for p in c_parts if p.get("text")]
            parsed = _extract_json_object("\n".join(texts))
            if parsed is None:
                self.last_error = f"no JSON in response (finishReason={finish_reason})"
                return None
            self.last_error = None
            return parsed
        except urllib.error.HTTPError as exc:
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                err_body = str(exc)
            self.last_error = f"HTTP {exc.code}: {err_body}"
            return None
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None

    def plan(self, job: System2PlanJob) -> EpochStampedSubgoal:
        frames = [rec.lowres_jpeg for rec in job.mini_clip[-2:] if rec.lowres_jpeg]
        if not frames:
            return self.fallback.plan(job)

        prompt = (
            "You are System 2 of a real-time Generalist Gaming Agent.\n"
            "Return ONLY a single raw JSON object (no prose) with keys:\n"
            '{"mode": "OPEN_OR_RESTART"|"ACTIVE_PLAY"|"ESCAPE_LOOP"|"CLICK_UI", '
            '"target_nx": float 0..1 or null, "target_ny": float 0..1 or null, '
            '"preferred_keys": [str], "avoid_keys": [str], "hotkey": str or null, "rationale": str}\n\n'
            f"Objective: {job.profile.raw_description}\n"
            f"Controls: {job.profile.raw_controls}\n"
            f"Elapsed: {job.elapsed_s:.1f}s | InMenu: {job.in_start_or_menu} | LoopCount: {job.macro_loop_count}\n"
            f"Active Failure Rules: {json.dumps(job.active_rules[:5])}\n"
            "Inspect the attached game frames (oldest to newest) and output the next subgoal JSON."
        )
        parsed = self.call_gemma(prompt, frames)
        if not parsed:
            return self.fallback.plan(job)

        mode = str(parsed.get("mode") or "ACTIVE_PLAY")
        if mode not in ("OPEN_OR_RESTART", "ACTIVE_PLAY", "ESCAPE_LOOP", "CLICK_UI"):
            mode = "ACTIVE_PLAY"

        tnx, tny = parsed.get("target_nx"), parsed.get("target_ny")
        target_xy: tuple[float, float] | None = None
        if isinstance(tnx, (int, float)) and isinstance(tny, (int, float)):
            if 0.0 <= float(tnx) <= 1.0 and 0.0 <= float(tny) <= 1.0:
                target_xy = (float(tnx), float(tny))

        pref = tuple(
            normalize_key(str(k)) for k in (parsed.get("preferred_keys") or [])[:4] if isinstance(k, str) and valid_key(k)
        )
        avoid = tuple(
            normalize_key(str(k)) for k in (parsed.get("avoid_keys") or [])[:4] if isinstance(k, str) and valid_key(k)
        )
        hk = parsed.get("hotkey")
        hotkey = normalize_key(str(hk)) if (isinstance(hk, str) and valid_key(hk)) else None

        return EpochStampedSubgoal(
            epoch_id=job.epoch_id,
            mode=mode,
            target_xy=target_xy,
            preferred_keys=pref,
            avoid_keys=avoid,
            hotkey_to_press=hotkey,
            rationale=str(parsed.get("rationale") or "gemma4_plan")[:100],
            backend_source=f"{self.name}:{self.model_id}",
        )

    def critique(self, job: FailureCriticJob, scratchpad: BoundedFailureScratchpad) -> dict[str, Any] | None:
        ev = job.event
        if ev.kind in ("ACTION_REFUSED", "HARNESS_RELOAD"):
            return self.fallback.critique(job, scratchpad)

        clip = ev.mini_clip
        selected = [clip[0], clip[-2], clip[-1]] if len(clip) >= 3 else clip
        jpegs = [rec.lowres_jpeg for rec in selected if rec.lowres_jpeg]
        if not jpegs:
            return self.fallback.critique(job, scratchpad)

        actions_trace = [
            {"t": round(r.elapsed_s, 2), "tool": r.action_tool, "params": r.action_params}
            for r in clip
        ]
        prompt = (
            "You are the Async Failure Critic of a Generalist Gaming Agent.\n"
            "Inspect the before-and-after frames leading to a failure/stuck trigger and return ONLY raw JSON:\n"
            '{"cause": str, "avoid_key": str or null, "fix_key": str or null}\n\n'
            f"Objective: {job.profile.raw_description}\n"
            f"Controls: {job.profile.raw_controls}\n"
            f"Trigger: {ev.kind} ({ev.reason})\n"
            f"Recent actions: {json.dumps(actions_trace)}\n"
        )
        parsed = self.call_gemma(prompt, jpegs)
        if not parsed:
            return self.fallback.critique(job, scratchpad)

        avoid_k = parsed.get("avoid_key")
        avoid_key = normalize_key(str(avoid_k)) if (isinstance(avoid_k, str) and valid_key(avoid_k)) else None
        fix_k = parsed.get("fix_key")
        fix_action = (
            {"tool": "press_key", "params": {"key": normalize_key(str(fix_k)), "hold_ms": 110}}
            if (isinstance(fix_k, str) and valid_key(fix_k))
            else None
        )
        cause = str(parsed.get("cause") or ev.reason)[:140]
        rule = scratchpad.upsert_rule(
            rule_key=f"gemma_{ev.kind.lower()}:{ev.context_dhash & 0xFFFF:04x}:{avoid_key or 'ctx'}",
            cause=cause,
            now_elapsed_s=ev.elapsed_s,
            avoid_key=avoid_key,
            fix_action=fix_action,
            context_dhash=ev.context_dhash,
            immediate_hard=False,
        )
        return {"rule_key": rule.rule_key, "strikes": rule.strike_count}


def probe_vllm_model(base_url: str, configured_model: str, timeout_s: float = 0.8) -> str | None:
    """Check if an offline vLLM server is listening on localhost and return its model ID."""
    url = f"{base_url.rstrip('/')}/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("data") or []
        if configured_model:
            return configured_model
        if models and isinstance(models[0], dict) and models[0].get("id"):
            return str(models[0]["id"])
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None
    return None


class SlowPathCoordinator:
    """Serialized asynchronous queue shared by System 2 Planner and Failure Critic (ADR-03)."""

    def __init__(self, config: AgentConfig, scratchpad: BoundedFailureScratchpad) -> None:
        self.config = config
        self.scratchpad = scratchpad

        self._heuristic = HeuristicCVSlowBackend(config)
        self._backend: HeuristicCVSlowBackend | VLLMSlowBackend | GemmaAPISlowBackend = self._select_backend()

        self._cond = threading.Condition()
        self._pending_critic: FailureCriticJob | None = None
        self._pending_plan: System2PlanJob | None = None
        self._latest_subgoal: EpochStampedSubgoal | None = None
        self._current_game_index: int = 0
        self._current_epoch_id: int = 1
        self._closed: bool = False

        # Telemetry counters
        self.plans_completed: int = 0
        self.plans_discarded_stale: int = 0
        self.critiques_completed: int = 0

        self._worker = threading.Thread(target=self._run_loop, name="gga-slow-worker", daemon=True)
        self._worker.start()

    def _select_backend(self) -> HeuristicCVSlowBackend | VLLMSlowBackend | GemmaAPISlowBackend:
        mode = (self.config.slow_backend or "auto").lower()
        if mode == "heuristic_cv":
            return self._heuristic

        is_kaggle_offline = Path("/kaggle/working").is_dir() or bool(
            os.environ.get("KAGGLE_IS_COMPETITION_RERUN")
        )
        if mode == "gemma_api" and not is_kaggle_offline and self.config.gemini_api_key:
            return GemmaAPISlowBackend(self.config, fallback=self._heuristic)

        model_id = probe_vllm_model(self.config.vllm_base_url, self.config.vllm_model)
        if model_id:
            return VLLMSlowBackend(self.config, model_id=model_id, fallback=self._heuristic)

        # Local auto-mode: if GEMINI_API_KEY is present off-Kaggle, use Gemma 4 cloud API!
        if mode == "auto" and not is_kaggle_offline and self.config.gemini_api_key:
            return GemmaAPISlowBackend(self.config, fallback=self._heuristic)

        return self._heuristic

    @property
    def backend_name(self) -> str:
        return self._backend.name

    def sync_epoch(self, game_index: int, epoch_id: int, is_new_game: bool) -> None:
        """Update current game/epoch pointers and drop obsolete queued requests."""
        with self._cond:
            self._current_game_index = game_index
            self._current_epoch_id = epoch_id
            if is_new_game:
                self._pending_critic = None
                self._pending_plan = None
                self._latest_subgoal = None
            elif self._pending_plan is not None and self._pending_plan.epoch_id != epoch_id:
                self._pending_plan = None
                self.plans_discarded_stale += 1

    def submit_plan(self, job: System2PlanJob) -> None:
        """Non-blocking submit of System 2 planning request (overwrites unstarted older request)."""
        with self._cond:
            if self._closed:
                return
            self._pending_plan = job
            self._cond.notify()

    def submit_critic(self, job: FailureCriticJob) -> None:
        """Non-blocking high-priority submit of Failure Critic request."""
        with self._cond:
            if self._closed:
                return
            self._pending_critic = job
            self._cond.notify()

    def latest_subgoal(self) -> EpochStampedSubgoal | None:
        with self._cond:
            return self._latest_subgoal

    def _run_loop(self) -> None:
        while True:
            with self._cond:
                while not self._closed and self._pending_critic is None and self._pending_plan is None:
                    self._cond.wait(timeout=1.0)
                if self._closed:
                    return

                # Priority 0: Failure Critic job first
                critic_job = self._pending_critic
                if critic_job is not None:
                    self._pending_critic = None
                    plan_job = None
                else:
                    plan_job = self._pending_plan
                    self._pending_plan = None

                cur_game = self._current_game_index
                cur_epoch = self._current_epoch_id

            if critic_job is not None:
                if critic_job.game_index == cur_game:
                    try:
                        res = self._backend.critique(critic_job, self.scratchpad)
                        if res is not None:
                            self.critiques_completed += 1
                    except Exception:
                        pass
                continue

            if plan_job is not None:
                # Skip before running if epoch already moved on
                if plan_job.game_index != cur_game or plan_job.epoch_id != cur_epoch:
                    with self._cond:
                        self.plans_discarded_stale += 1
                    continue
                try:
                    subgoal = self._backend.plan(plan_job)
                except Exception:
                    continue
                with self._cond:
                    # FMEA-1: Epoch check AFTER slow-path deliberation finishes!
                    if (
                        plan_job.game_index == self._current_game_index
                        and subgoal.epoch_id == self._current_epoch_id
                    ):
                        self._latest_subgoal = subgoal
                        self.plans_completed += 1
                    else:
                        self.plans_discarded_stale += 1

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._worker.join(timeout=1.0)


# ===========================================================================
# MODULE: agent.py
# ===========================================================================

class Agent:
    """Generalist Gaming Agent v1.0 — Asynchronous Dual-System Real-Time Controller."""

    def __init__(self, config: AgentConfig | None = None) -> None:
        self.config = config or AgentConfig()
        self.scratchpad = BoundedFailureScratchpad(self.config)
        self.guardrails = GuardrailLayer(self.config)
        self.system1 = System1Executor(self.config, self.scratchpad)
        self.slow_path = SlowPathCoordinator(self.config, self.scratchpad)

        self._profile: ControlProfile = ControlProfile()
        self._last_dispatched_tool: str = "none"
        self._last_dispatched_params: dict[str, Any] = {}
        self._last_plan_submit_s: float = -999.0

    def _extract_viewport(self, obs: Observation, tools: list[ToolSpec]) -> tuple[int, int]:
        info = obs.info or {}
        w = int(info.get("width") or 0)
        h = int(info.get("height") or 0)
        if w > 0 and h > 0:
            return w, h
        for t in tools:
            if t.name == "click":
                props = (t.parameters or {}).get("properties") or {}
                if "x" in props and "y" in props:
                    w = int(props["x"].get("maximum", 639)) + 1
                    h = int(props["y"].get("maximum", 479)) + 1
                    return w, h
        return 1600, 1000

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        """Non-blocking real-time decision step (target <50 ms CPU, strict <130 ms grid cutoff)."""
        t0 = time.perf_counter()
        try:
            w, h = self._extract_viewport(obs, tools)
            features = extract_frame_features(
                obs.image,
                obs.frames,
                viewport_w=w,
                viewport_h=h,
                config=self.config,
            )

            report = self.guardrails.update(
                elapsed_s=float(obs.elapsed_s),
                last_action=obs.last_action,
                features=features,
                prev_dispatched_tool=self._last_dispatched_tool,
                prev_dispatched_params=self._last_dispatched_params,
            )

            # Reset per-game brief profile, scratchpad, and async queues on game boundary
            if report.is_new_game:
                info = obs.info or {}
                self._profile = parse_brief(
                    str(info.get("description") or ""),
                    str(info.get("controls") or ""),
                )
                self.scratchpad.reset()
                self._last_plan_submit_s = -999.0
                self._last_dispatched_tool = "none"
                self._last_dispatched_params = {}

            self.slow_path.sync_epoch(
                game_index=self.guardrails.game_index,
                epoch_id=report.epoch_id,
                is_new_game=report.is_new_game,
            )

            # Dispatch Failure Critic asynchronously whenever a deterministic trigger fires
            if report.failure_event is not None:
                self.slow_path.submit_critic(
                    FailureCriticJob(
                        game_index=self.guardrails.game_index,
                        epoch_id=report.epoch_id,
                        viewport_w=w,
                        viewport_h=h,
                        profile=self._profile,
                        event=report.failure_event,
                    )
                )

            # Dispatch System 2 Planner asynchronously on epoch changes, loops, or routine cadence
            need_plan = (
                report.epoch_changed
                or report.macro_loop_count >= 2
                or (float(obs.elapsed_s) - self._last_plan_submit_s) >= self.config.system2_plan_interval_s
            )
            if need_plan:
                self._last_plan_submit_s = float(obs.elapsed_s)
                self.slow_path.submit_plan(
                    System2PlanJob(
                        game_index=self.guardrails.game_index,
                        epoch_id=report.epoch_id,
                        elapsed_s=float(obs.elapsed_s),
                        viewport_w=w,
                        viewport_h=h,
                        in_start_or_menu=report.in_start_or_menu,
                        macro_loop_count=report.macro_loop_count,
                        hud_progress_total=report.hud_progress_total,
                        ui_buttons=list(features.ui_buttons),
                        profile=self._profile,
                        mini_clip=self.guardrails.ring.recent(4),
                        active_rules=self.scratchpad.snapshot_summary(float(obs.elapsed_s)),
                    )
                )

            # Fast-path System 1 reactive execution (never waits for slow_path!)
            subgoal = self.slow_path.latest_subgoal()
            action = self.system1.act(
                obs=obs,
                tools=tools,
                features=features,
                profile=self._profile,
                report=report,
                latest_subgoal=subgoal,
            )

            self._last_dispatched_tool = action.tool
            self._last_dispatched_params = dict(action.params)

            step_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if self.config.enable_verbose_meta:
                telemetry = {
                    **(action.meta or {}),
                    "game_idx": self.guardrails.game_index,
                    "turn": self.guardrails.turn,
                    "epoch": report.epoch_id,
                    "archetype": self._profile.archetype,
                    "backend": self.slow_path.backend_name,
                    "step_ms": step_ms,
                    "p_delta": round(report.pixel_delta, 4),
                    "hud_prog": report.hud_progress_total,
                    "rules": len(self.scratchpad),
                    "s2_ok": self.slow_path.plans_completed,
                    "s2_drop": self.slow_path.plans_discarded_stale + self.system1.dropped_stale_plans,
                    "preempt": self.system1.preemptions,
                }
                if report.failure_event is not None:
                    telemetry["trigger"] = report.failure_event.kind
                if subgoal is not None and subgoal.epoch_id == report.epoch_id:
                    telemetry["s2_mode"] = subgoal.mode
                action.meta = sanitize_json_value(telemetry)

            return action
        except Exception as exc:
            # Hard resilience guarantee: never crash the inference server
            return fallback_action({"agent_step_recovered": str(exc)[:160]})

    def close(self) -> None:
        self.slow_path.close()
