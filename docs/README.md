# `docs/` — Documentation Index

| Document | Contents |
| :--- | :--- |
| [01_architecture_and_fmea.md](./01_architecture_and_fmea.md) | Dual-System architecture diagram, module responsibilities, ADRs 01–06, FMEA 1–5 guardrails, and v1.0 adaptations vs. the draft design. |
| [02_local_setup_and_gemma_api.md](./02_local_setup_and_gemma_api.md) | Windows Python/Playwright setup, running fast FMEA tests, and testing live multimodal **Gemma 4** (`gemma-4-26b-a4b-it` / `31b-it`) via Google AI Studio API with 0 GB VRAM. |
| [03_benchmarking_and_scoring.md](./03_benchmarking_and_scoring.md) | 5-genre benchmark design (`Racing`, `Action`, `Adventure`, `Strategy`, `Puzzle`), local ground-truth score readers, competitor baselines, and Kaggle normalization formulas. |
| [04_kaggle_deployment_guide.md](./04_kaggle_deployment_guide.md) | Step-by-step Kaggle submission workflow: Day-1 baseline submission + offline **Gemma 4** & `vLLM` wheels on NVIDIA RTX Pro 6000 (96 GB VRAM). |
| [GGA_System_Architecture_Draft_v1.docx](./GGA_System_Architecture_Draft_v1.docx) | Original technical architecture design document (v1.0 draft). |
