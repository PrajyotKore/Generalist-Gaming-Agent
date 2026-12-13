# Multi-Genre Local Benchmarking & Scoring Methodology

The official GGA public dataset withholds `gga/readers/` so that the 28 hidden evaluation game IDs are not leaked. However, `DataSet/games.json` publishes the exact **Human Reference Baselines (`score = 1.0`)**, **Floors (`score = 0.0`)**, and normalization equations (`gga/scoring.py`) for the 4 sample genres.

To measure real progress locally before spending 6-hour Kaggle submission reruns, `benchmarks/` adds **evaluation-side local score readers** (strictly invisible to the agent) plus a **5th synthetic Puzzle genre (`grid_2048`)**.

---

## 1. The 5-Genre Benchmark Suite

All 5 games run through the exact GGA lockstep Chromium protocol (`20 FPS`, `4-frame` decision grid, deterministic `GGA_SEED=20260927`) with **`game_id`, `title`, and `genre` stripped from `obs.info`** to strictly simulate the 28 unseen private Kaggle games:

| # | Genre | Game ID | Source | Metric | Official 10m Human Ref | Floor |
| :---: | :--- | :--- | :--- | :--- | ---: | ---: |
| 1 | **Racing** | `off_line` | Official Sample | Line survival time score (`window.score / 10`) | `781` | `0` |
| 2 | **Action** | `asteroid_capitalist` | Official Sample | Dollars earned (`__ggaAC.score`) | `5760` | `0` |
| 3 | **Adventure** | `blarglike` | Official Sample | `floor × nutrients` (`global.gmlplayer_score`) | `902` | `1` |
| 4 | **Strategy** | `cavebots` | Official Sample | Best single-battle `survival_seconds` | `600` | `0` |
| 5 | **Puzzle** | `grid_2048` | Local Synthetic HTML5 | Tile merge score (`__ggaGroundTruthRead`) | `2048` | `0` |

---

## 2. Competitor Baselines (`benchmarks/baselines.py`)

Every benchmark run compares agents head-to-head on identical seeds and identical frame horizons:

1. **`idle`**: Always replies `skip` (verifies the `0.000` zero-progress floor).
2. **`random`**: Seeded uniform random valid clicks and keyboard presses (`seed=42`).
3. **`kaggle_starter`**: The official organizer starter template from `DataSet/submission/agent.py` (`Space → Enter → Center Click → hold ArrowRight`).
4. **`gga_cpu`**: Our full Asynchronous Dual-System agent running `HeuristicCVSlowBackend` (0 GB VRAM).
5. **`gga_gemma4`**: Our full Asynchronous Dual-System agent with live **Gemma 4** (`gemma-4-26b-a4b-it` / `gemma-4-31b-it`) as System 2 + Async Failure Critic.

---

## 3. Running the Benchmark

```powershell
# Run all 4 Zero-LLM agents across all 5 genres (fast ~5 min sweep)
C:\Users\pakor\miniconda3\python.exe -m benchmarks.runner --agents idle,random,kaggle_starter,gga_cpu --steps 20

# Include Gemma 4 API ablation
C:\Users\pakor\miniconda3\python.exe -m benchmarks.runner --agents kaggle_starter,gga_cpu,gga_gemma4 --steps 20 --model gemma-4-26b-a4b-it
```

Outputs are written automatically to:
* `benchmarks/results/latest_benchmark.md` (leaderboard tables & per-genre telemetry)
* `benchmarks/results/latest_benchmark.json` (machine-readable metrics for plotting)

---

## 4. Local vs. Kaggle Score Caveats

* **Horizon Scaling**: On CPU-only Windows, headless Chromium software rendering runs slower than real-time (~4–5 s wall time per 200 ms game tick). Local sweeps therefore use fixed short horizons (e.g., `18–30` steps = `3.6–6.0 s` of game time) and report both **Raw Game Score** and **Horizon-Scaled `[0, 1]`** alongside the full **10-minute `[0, 1]`** scale.
* **Authoritative Score**: True 10-minute normalized scores across all 32 games (16 Public + 16 Private) are always measured by Kaggle's evaluation gateway during submission reruns.
