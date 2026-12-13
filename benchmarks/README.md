# `benchmarks/` — 5-Genre Local Benchmark & Baseline Suite

Evaluates competing agents head-to-head across **5 distinct game genres** in strict blind zero-shot mode (`game_id`, `title`, and `genre` stripped from `obs.info`) using the exact GGA lockstep harness (`20 FPS / 4-frame grid`, fixed `GGA_SEED`).

## Included Genres & Ground-Truth Readers

| Genre | Game ID | Source | Ground-Truth Metric | 10m Human Ref |
| :--- | :--- | :--- | :--- | ---: |
| **Racing** | `off_line` | `DataSet/assets` | Line-time score (`window.score / 10`) | `781` |
| **Action** | `asteroid_capitalist` | `DataSet/assets` | Dollars earned (`__ggaAC.score`, in-memory route patch) | `5760` |
| **Adventure** | `blarglike` | `DataSet/assets` | `floor × nutrients` (`global.gmlplayer_score`) | `902` (floor `1`) |
| **Strategy** | `cavebots` | `DataSet/assets` | Single-battle `survival_seconds` | `600` |
| **Puzzle** | `grid_2048` | `benchmarks/synthetic_games/grid_2048` | Tile merge score (`__ggaGroundTruthRead`) | `2048` |

> **Honesty Guarantee**: `local_readers.py` runs strictly on the evaluator side and never touches `DataSet/` on disk. Agents receive only raw JPEG pixels and the natural-language brief.

## Files
* **`baselines.py`** — Standardized competitor agents: `idle`, `random`, `kaggle_starter` (`DataSet/submission/agent.py`), `gga_cpu`, and `gga_gemma4`.
* **`local_readers.py`** — Ground-truth score readers and `[0, 1]` Kaggle normalizer (`normalize_score`).
* **`runner.py`** — Cross-platform Windows/Linux multi-agent benchmark CLI & Markdown/JSON leaderboard generator.
* **`synthetic_games/grid_2048/index.html`** — Self-contained 5th-genre HTML5 Canvas Puzzle game implementing the standard GGA `__ggaGroundTruthRead()` interface.
* **`results/`** — Output directory for `latest_benchmark.md` and `latest_benchmark.json`.

## Usage Examples

```powershell
# Compare 4 Zero-LLM baselines across all 5 genres
python -m benchmarks.runner --agents idle,random,kaggle_starter,gga_cpu --steps 18

# Single-genre quick comparison (including Gemma 4 API)
python -m benchmarks.runner --agents kaggle_starter,gga_cpu,gga_gemma4 --games grid_2048,off_line --steps 18

# Override Gemma 4 model variant
python -m benchmarks.runner --agents gga_cpu,gga_gemma4 --games off_line --steps 18 --model gemma-4-31b-it
```
