"""Bounded Failure Scratchpad with strike escalation and TTL decay.

Implements Section 4.4 & FMEA-2 (Memory Poisoning Guardrail):
- Thread-safe read/write access between Async Failure Critic and System 1
- Capped at 5-8 deduplicated causal rules to bound memory and VLM KV-cache size
- strike_count == 1 -> soft hypothesis; strike_count >= 2 -> hard guardrail
- Automatic 2-3 minute TTL expiration so coincidental failures never poison a 10-min run
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from .config import AgentConfig
from .guardrails import hamming64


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
