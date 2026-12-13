# Wipro Stage 2 Assessment — Submission Pack (Generalist Gaming Agent)

**Deadline:** Monday, 14 December 2026, 11:59 PM IST  
**Deliverables Status:**
- [ ] **1. Benchmark & Evaluation Evidence** — Reproducible 5-Genre Blind Benchmark + Gemma 4 API Evaluation on GitHub (`README.md` with visuals + live Replay UI), plus transparent note on Kaggle's 6-hour offline rerun window
- [ ] **2. Kaggle Identity** — Your Kaggle display name & profile URL
- [ ] **3. Technical Documentation** — Complete report below & under `docs/`
- [ ] **4. Short Demo Video (< 5 minutes)** — 4 min 15 sec script below

---

## Part 1: Email Draft

**Subject:** Stage 2 Assessment Submission – Generalist Gaming Agent (Kaggle) – Prajyot Anil Kore

Dear Hiring Team,

Thank you for the opportunity to participate in Stage 2 of the selection process. Please find below my submission for the **Generalist Gaming Agent (Kaggle)** practical agentic AI assessment:

1. **Kaggle Identity**
   * **Display Name:** `[INSERT YOUR KAGGLE DISPLAY NAME]`
   * **Profile URL:** `https://www.kaggle.com/[INSERT-YOUR-USERNAME]`

2. **Benchmark & Evaluation Evidence (GitHub Repository + Gemma 4 Live Evaluation)**
   * **GitHub Repository:** `[INSERT YOUR GITHUB REPOSITORY URL]`
   * **Note on Kaggle Public Leaderboard Screenshot:** Due to the tight turnaround window and Kaggle's ~6-hour offline evaluation rerun cycle (alongside local laptop compute constraints without a local 30B+ GPU), live multimodal evaluation was conducted via the **Gemma 4 API** (`gemma-4-31b-it` & `gemma-4-26b-a4b-it`) directly on the **official Kaggle GGA 20 FPS lockstep Chromium harness**.
   * Full reproducible multi-agent benchmarks across **5 selected genres** (`Racing`, `Action`, `Adventure`, `Strategy`, and a 5th synthetic `Puzzle` genre)—including comparison charts, gameplay snapshots, latency SLA telemetry, and comparisons against `idle`, `random`, and Kaggle's official starter agent—are published directly in the GitHub repository's main `README.md`.
   * The self-contained offline Kaggle notebook (`notebooks/02_gga_kaggle_submission.ipynb`) and offline `vLLM` wheel packager (`notebooks/03_kaggle_offline_vllm_packager.ipynb`) are built and preflight-verified for Kaggle's offline NVIDIA RTX Pro 6000 (96 GB VRAM) evaluation environment.

3. **Technical Documentation**
   * Attached as `GGA_Technical_Documentation_Prajyot_Kore.pdf` (also available in `docs/` on GitHub).

4. **Short Demo Video (< 5 Minutes)**
   * **Video Link / Attachment:** `[INSERT VIDEO LINK OR ATTACHED .MP4]` (Duration: ~4 min 15 sec).

Best regards,  
**Prajyot Anil Kore**  
`[YOUR PHONE NUMBER]`  
`[YOUR LINKEDIN URL]`  
`[YOUR GITHUB REPO URL]`

---

## Part 2: Documentation & Video Assets Index
* **Main GitHub Showcase (`README.md`)**: Embeds `docs/assets/architecture_diagram.png`, `docs/assets/benchmark_5genre_chart.png`, and `docs/assets/gameplay_replays_strip.png` alongside the 5 selected genres and benchmark table.
* **Technical Guides**: `docs/01_architecture_and_fmea.md`, `docs/02_local_setup_and_gemma_api.md`, `docs/03_benchmarking_and_scoring.md`, `docs/04_kaggle_deployment_guide.md`.
* **Raw Benchmark Report**: `benchmarks/results/latest_benchmark.md`.
