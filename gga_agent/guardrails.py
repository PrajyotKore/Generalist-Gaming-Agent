"""Deterministic CPU Guardrail Layer (<5 ms per tick, 0 GB VRAM).

Implements Section 4.1 & ADR-05 / ADR-06 of GGA System Architecture v1.0:
- Fast downsampled frame feature extraction (RGB/Gray thumb, 64-bit dHash, UI boxes)
- RollingRingBuffer (5-10 s causal history for before/after failure mini-clips)
- EpochManager (monotonic epoch_id invalidating stale System 2 Ghost Commands)
- PerceptualHashLoopDetector (3+ revisits with 0 HUD progress -> macro_stuck)
- HUDProgressTracker (zero-dependency top/bottom HUD band change & progress proxy)
- DeterministicFailureTrigger (action refusals, micro-stuck, loop alerts, death returns)
"""
from __future__ import annotations

import io
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from .config import AgentConfig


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
