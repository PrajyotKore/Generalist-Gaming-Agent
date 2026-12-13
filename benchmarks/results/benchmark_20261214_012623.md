# GGA 5-Genre Multi-Agent Benchmark Report

- **Horizon per game**: `18` decision steps (`3.6 s` of game time @ 20 FPS, fixed `GGA_SEED=20260927`)
- **Evaluation Protocol**: Strict blind zero-shot (`game_id`, `title`, and `genre` stripped from `obs.info`)
- **Scoring**: Exact live game metrics normalized against official Human Reference (`games.json`). Both **Horizon-Scaled `[0, 1]`** (adjusted for local episode duration) and **Raw Game Metric** are reported.

## 1. Overall Agent Leaderboard (Mean Across All 5 Genres)

| Agent | Mean Horizon Score `[0, 1]` | Mean 10m Raw Norm `[0, 1]` | Total Refusals | Mean p95 `step()` ms | SLA (`<130 ms`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `random` | **0.3444** | 0.0044 | 0 | 0.1 ms | PASS |
| `gga_gemma4` | **0.2762** | 0.0051 | 0 | 56.7 ms | PASS |
| `gga_cpu` | **0.2651** | 0.0050 | 0 | 54.4 ms | PASS |
| `kaggle_starter` | **0.2614** | 0.0016 | 0 | 0.0 ms | PASS |
| `idle` | **0.0000** | 0.0000 | 0 | 0.0 ms | PASS |

## 2. Per-Genre Breakdown (Raw Score & Horizon-Normalized `[0, 1]`)

| Genre | Game | Metric (10m Ref) | `kaggle_starter` | `idle` | `random` | `gga_cpu` | `gga_gemma4` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Puzzle | `grid_2048` | merge_score (2048) | 0 (`0.000`) | 0 (`0.000`) | 36 (`1.000`) | 4 (`0.326`) | 4 (`0.326`) |
| Racing | `off_line` | line_time_score (781) | 3 (`0.640`) | 0 (`0.000`) | 0 (`0.000`) | 18 (`1.000`) | 18 (`1.000`) |
| Action | `asteroid_capitalist` | dollars (5760) | 0 (`0.000`) | 0 (`0.000`) | 0 (`0.000`) | 0 (`0.000`) | 0 (`0.000`) |
| Adventure | `blarglike` | floor_x_nutrients (902) | 0 (`0.000`) | 0 (`0.000`) | 1 (`0.000`) | 1 (`0.000`) | 1 (`0.000`) |
| Strategy | `cavebots` | survival_seconds (600) | 2.4 (`0.667`) | 0 (`0.000`) | 2.6 (`0.722`) | 0 (`0.000`) | 0.2 (`0.056`) |

## 3. Detailed Telemetry per Run

| Agent | Game | Genre | Raw Best | Horizon `[0,1]` | p50 ms | p95 ms | Refusals | Zero-Shot Archetype | S2 Ok/Drop |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `kaggle_starter` | `grid_2048` | Puzzle | 0 | 0.000 | 0.0 | 0.0 | 0 | `-` | 0/0 |
| `idle` | `off_line` | Racing | 0 | 0.000 | 0.0 | 0.0 | 0 | `-` | 0/0 |
| `random` | `off_line` | Racing | 0 | 0.000 | 0.0 | 0.0 | 0 | `-` | 0/0 |
| `kaggle_starter` | `off_line` | Racing | 3 | 0.640 | 0.0 | 0.0 | 0 | `-` | 0/0 |
| `gga_cpu` | `off_line` | Racing | 18 | 1.000 | 30.3 | 40.8 | 0 | `REFLEX_STEER` | 3/1 |
| `gga_gemma4` | `off_line` | Racing | 18 | 1.000 | 29.0 | 32.4 | 0 | `REFLEX_STEER` | 3/1 |
| `idle` | `asteroid_capitalist` | Action | 0 | 0.000 | 0.0 | 0.0 | 0 | `-` | 0/0 |
| `random` | `asteroid_capitalist` | Action | 0 | 0.000 | 0.0 | 0.1 | 0 | `-` | 0/0 |
| `kaggle_starter` | `asteroid_capitalist` | Action | 0 | 0.000 | 0.0 | 0.0 | 0 | `-` | 0/0 |
| `gga_cpu` | `asteroid_capitalist` | Action | 0 | 0.000 | 56.4 | 66.8 | 0 | `TWIN_STICK_SHOOTER` | 3/1 |
| `gga_gemma4` | `asteroid_capitalist` | Action | 0 | 0.000 | 60.9 | 76.7 | 0 | `TWIN_STICK_SHOOTER` | 3/2 |
| `idle` | `blarglike` | Adventure | 0 | 0.000 | 0.0 | 0.0 | 0 | `-` | 0/0 |
| `random` | `blarglike` | Adventure | 1 | 0.000 | 0.0 | 0.1 | 0 | `-` | 0/0 |
| `kaggle_starter` | `blarglike` | Adventure | 0 | 0.000 | 0.0 | 0.0 | 0 | `-` | 0/0 |
| `gga_cpu` | `blarglike` | Adventure | 1 | 0.000 | 71.2 | 81.9 | 0 | `TURN_BASED_GRID` | 3/1 |
| `gga_gemma4` | `blarglike` | Adventure | 1 | 0.000 | 63.6 | 88.0 | 0 | `TURN_BASED_GRID` | 3/2 |
| `idle` | `cavebots` | Strategy | 0 | 0.000 | 0.0 | 0.0 | 0 | `-` | 0/0 |
| `random` | `cavebots` | Strategy | 2.6 | 0.722 | 0.0 | 0.1 | 0 | `-` | 0/0 |
| `kaggle_starter` | `cavebots` | Strategy | 2.4 | 0.667 | 0.0 | 0.1 | 0 | `-` | 0/0 |
| `gga_cpu` | `cavebots` | Strategy | 0 | 0.000 | 37.5 | 52.5 | 0 | `POINTER_STRATEGY` | 3/1 |
| `gga_gemma4` | `cavebots` | Strategy | 0.2 | 0.056 | 37.0 | 56.0 | 0 | `POINTER_STRATEGY` | 3/1 |
| `idle` | `grid_2048` | Puzzle | 0 | 0.000 | 0.0 | 0.0 | 0 | `-` | 0/0 |
| `random` | `grid_2048` | Puzzle | 36 | 1.000 | 0.0 | 0.1 | 0 | `-` | 0/0 |
| `gga_cpu` | `grid_2048` | Puzzle | 4 | 0.326 | 21.9 | 30.0 | 0 | `TURN_BASED_GRID` | 3/1 |
| `gga_gemma4` | `grid_2048` | Puzzle | 4 | 0.326 | 21.6 | 30.6 | 0 | `TURN_BASED_GRID` | 3/2 |
