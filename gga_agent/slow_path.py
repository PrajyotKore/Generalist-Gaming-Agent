"""Slow Path — Serialized Async Queue for System 2 Planner & Failure Critic.

Implements Sections 4.3, 4.4 & ADR-01, ADR-02, ADR-03, ADR-05:
- Single background daemon thread serializing System 2 and Failure Critic jobs
  (Failure Critic has higher priority; unstarted stale System 2 jobs are overwritten)
- Pluggable SlowPathBackend:
    1. HeuristicCVSlowBackend: 100% Zero-LLM CPU visual analyzer (0 GB VRAM) +
       optional simulated latency for local FMEA async race verification.
    2. VLLMSlowBackend: Offline OpenAI-compatible vLLM client (localhost:8000)
       using compact base64 JPEG mini-clips and structured JSON output, with
       per-call fallback to HeuristicCVSlowBackend.
- Strict Epoch-ID validation on System 2 subgoals (prevents Ghost Commands) and
  Game-Index scoping on Failure Critic rules (prevents cross-game rule leakage).
"""
from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gga.protocol import normalize_key, valid_key

from .brief_parser import ControlProfile
from .config import AgentConfig
from .guardrails import FailureEvent, TickRecord
from .scratchpad import BoundedFailureScratchpad
from .system1 import EpochStampedSubgoal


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
