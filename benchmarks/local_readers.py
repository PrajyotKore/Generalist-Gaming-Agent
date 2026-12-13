"""Local-only ground-truth score readers and [0, 1] Kaggle normalizers for 5 game genres.

Strictly used ONLY by `benchmarks/runner.py` on the evaluation side (never imported
or accessed by `gga_agent/` or `/kaggle/working/agent.py`, which remain 100% blind
zero-shot pixel+brief agents).

Covers 5 distinct genres:
1. Racing    (`off_line`)            -> reference 781, floor 0
2. Action    (`asteroid_capitalist`) -> reference 5760 dollars, floor 0
3. Adventure (`blarglike`)           -> reference 902 (floor * nutrients), floor 1
4. Strategy  (`cavebots`)            -> reference 600 survival_seconds, floor 0
5. Puzzle    (`grid_2048`)           -> reference 2048 merge score, floor 0
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_GAMES_DIR = REPO_ROOT / "benchmarks" / "synthetic_games"


@dataclass(frozen=True, slots=True)
class BenchmarkGameMeta:
    game_id: str
    title: str
    genre: str
    reference: float
    floor: float
    direction: str = "maximize"
    metric_name: str = "score"
    is_synthetic: bool = False


FIVE_GENRE_BENCHMARK: dict[str, BenchmarkGameMeta] = {
    "off_line": BenchmarkGameMeta(
        game_id="off_line",
        title="Off Line",
        genre="Racing",
        reference=781.0,
        floor=0.0,
        metric_name="line_time_score",
    ),
    "asteroid_capitalist": BenchmarkGameMeta(
        game_id="asteroid_capitalist",
        title="Asteroid Capitalist",
        genre="Action",
        reference=5760.0,
        floor=0.0,
        metric_name="dollars",
    ),
    "blarglike": BenchmarkGameMeta(
        game_id="blarglike",
        title="Blarglike",
        genre="Adventure",
        reference=902.0,
        floor=1.0,
        metric_name="floor_x_nutrients",
    ),
    "cavebots": BenchmarkGameMeta(
        game_id="cavebots",
        title="Cavebots",
        genre="Strategy",
        reference=600.0,
        floor=0.0,
        metric_name="survival_seconds",
    ),
    "grid_2048": BenchmarkGameMeta(
        game_id="grid_2048",
        title="Grid 2048",
        genre="Puzzle",
        reference=2048.0,
        floor=0.0,
        metric_name="merge_score",
        is_synthetic=True,
    ),
}


def normalize_score(raw_value: float | None, meta: BenchmarkGameMeta, scale_factor: float = 1.0) -> float:
    """Apply the official GGA organizer normalization rule (`gga.scoring.normalize`).

    `scale_factor` (default 1.0 = full 10-minute competition scale) can optionally
    report a time-scaled reference for short local episodes alongside the raw
    10-minute competition score.
    """
    if raw_value is None or not math.isfinite(raw_value):
        return 0.0
    ref = max(meta.floor + 1e-6, meta.reference * scale_factor)
    frac = (float(raw_value) - meta.floor) / (ref - meta.floor)
    return min(1.0, max(0.0, frac))


# In-memory Playwright JS expressions to read live ground-truth state without touching DataSet/ on disk
JS_READERS: dict[str, str] = {
    "off_line": r"""() => {
        try {
            const playing = typeof gameScene !== 'undefined' && gameScene && !!gameScene.visible;
            const cur = typeof score === 'number' ? Math.floor(score / 10) : 0;
            const hi = typeof highScore !== 'undefined' ? Number(highScore) || 0 : 0;
            return { state: playing ? 'playing' : 'menu', value: cur, best_value: Math.max(cur, hi) };
        } catch (e) {
            return { state: 'unavailable', value: 0, error: String(e) };
        }
    }""",
    "asteroid_capitalist": r"""() => {
        try {
            if (globalThis.__ggaAC) {
                const st = globalThis.__ggaAC.world ? 'playing' : 'menu';
                const val = Number(globalThis.__ggaAC.score || 0);
                return { state: st, value: val };
            }
            return { state: 'unavailable', value: 0 };
        } catch (e) {
            return { state: 'unavailable', value: 0, error: String(e) };
        }
    }""",
    "blarglike": r"""() => {
        try {
            const g = typeof global !== 'undefined' ? global : globalThis.global;
            if (!g) return { state: 'unavailable', value: 0 };
            const sc = Number(g.gmlplayer_score || 0);
            const hi = Number(g.gmlhigh_score || 0);
            const hp = Number(g.gmlplayer_health ?? -1);
            const fl = Number(g.gmlplayer_floor || 0);
            const st = fl <= 0 ? 'menu' : (hp <= 0 ? 'terminal' : 'playing');
            return { state: st, value: sc, best_value: Math.max(sc, hi), floor: fl, hp: hp };
        } catch (e) {
            return { state: 'unavailable', value: 0, error: String(e) };
        }
    }""",
    "grid_2048": r"""() => {
        if (typeof globalThis.__ggaGroundTruthRead === 'function') {
            return globalThis.__ggaGroundTruthRead();
        }
        return { state: 'unavailable', value: 0 };
    }""",
}

# In-memory route patch for asteroid_capitalist's webpack bundle (exposes score object x without touching disk)
ASTEROID_PATCH_ANCHOR = "x.game=Et,x.app=Ct,x.messageBus=St()"
ASTEROID_PATCH_REPLACEMENT = "x.game=Et,x.app=Ct,x.messageBus=St(),globalThis.__ggaAC=x"


class LocalScoreTracker:
    """Tracks exact per-episode best raw score for any of the 5 benchmark games."""

    def __init__(self, game_id: str) -> None:
        self.game_id = game_id
        self.meta = FIVE_GENRE_BENCHMARK[game_id]
        self.best_raw: float = 0.0
        self.last_raw: float = 0.0
        self.last_state: str = "loading"

        # State-based survival clock for WASM cavebots (matches games.json 1:1 battle clock spec)
        self._initial_thumb: np.ndarray | None = None
        self._in_battle: bool = False
        self._battle_start_s: float = 0.0

    def update_from_js(self, reading: dict[str, Any] | None) -> None:
        if not isinstance(reading, dict):
            return
        st = str(reading.get("state") or "unavailable")
        self.last_state = st
        val = reading.get("value")
        best = reading.get("best_value")
        if isinstance(val, (int, float)) and math.isfinite(val):
            self.last_raw = float(val)
            if st in ("playing", "terminal"):
                self.best_raw = max(self.best_raw, float(val))
        if isinstance(best, (int, float)) and math.isfinite(best):
            self.best_raw = max(self.best_raw, float(best))

    def update_cavebots_visual(self, elapsed_s: float, thumb_gray: np.ndarray) -> None:
        """Track single-battle survival seconds once PLAY leaves the title screen."""
        if self._initial_thumb is None:
            self._initial_thumb = thumb_gray
            self.last_state = "menu"
            return
        diff_from_menu = float(np.mean(np.abs(thumb_gray - self._initial_thumb) > 0.08))
        if not self._in_battle:
            if diff_from_menu > 0.12:
                self._in_battle = True
                self._battle_start_s = elapsed_s
                self.last_state = "playing"
        else:
            if diff_from_menu <= 0.03:
                # Returned to title screen -> battle ended
                self._in_battle = False
                self.last_state = "menu"
            else:
                cur_survival = max(0.0, elapsed_s - self._battle_start_s)
                self.last_raw = round(cur_survival, 2)
                self.best_raw = max(self.best_raw, self.last_raw)
                self.last_state = "playing"
