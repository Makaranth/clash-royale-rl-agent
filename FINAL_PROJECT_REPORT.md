# Final Project Report — PS-AI-02: Clash Royale RL Agent

**Repository:** `Makaranth/clash-royale-rl-agent`  
**Recommended Checkpoint:** [`submission/checkpoints/epoch_250.pt`](submission/checkpoints/epoch_250.pt) (SHA-256: `770da7b081ba60344f85bcd07456ef05da4b76e3159473b531a1ef0a6541489a`)  
**Parameter Budget:** 1,899,992 trainable parameters (< 10,000,000 limit)

---

## 1. Executive Summary

This project implements an autonomous Reinforcement Learning (RL) agent trained from random weights to play **Clash Royale** (2.6 Hog Cycle) inside a deterministic, high-throughput C++17 simulator exposed to Python via `pybind11`. The policy network (`MicroRoyaleNet`) combines a spatial Convolutional Neural Network (CNN) with a 256-unit Long Short-Term Memory (LSTM) network and is trained via recurrent Proximal Policy Optimization (PPO) after a behavior-cloning warm-up against a rules-based simulator teacher.

In addition to the local simulator and RL stack, the repository includes a **read-only Windows perception pipeline** that captures live or recorded gameplay via Windows Graphics Capture (WGC), detects units and elixir, tracks deployments across frames, estimates opponent elixir and card cycle, and injects those features into the policy's 13,977-float observation vector.

---

## 2. System Architecture

The system is organized into four decoupled layers:

```mermaid
flowchart LR
  subgraph Simulator["Deterministic C++17 Engine (include/, src/)"]
    E["ClashRoyaleEnv (10 ticks/s, 132 cards, 41 Evos)"]
  end

  subgraph RL["Recurrent PPO Stack (python_ai/)"]
    O["13,977-float Observation"]
    N["MicroRoyaleNet (CNN + 256-unit LSTM, 1.90M params)"]
    A["2-Step Masked Action (Card -> 612-cell Grid)"]
  end

  subgraph Vision["Read-Only Perception (perception/)"]
    W["WGC / PNG Frame Capture"]
    D["ONNX Unit & Card Detectors"]
    T["Unit Tracker & Opponent Cycle Estimator"]
  end

  subgraph Tooling["Evaluation & Visualization"]
    V["Offline Replay Viewer (web/viewer.html)"]
    J["Judge Dashboard (dashboard.html)"]
  end

  E --> O --> N --> A --> E
  W --> D --> T --> O
  E --> V
  N --> J
```

### Key Components
- **Deterministic C++17 Simulator (`include/`, `src/`):** Runs a full 3-minute match in ~10 ms on a single CPU core (~20,000× real time) and supports `snapshot()` for microsecond-scale lookahead. Verified by 715 Catch2 test cases.
- **Policy Network (`python_ai/models/net.py`):** `MicroRoyaleNet` processes a 21-channel spatial board grid alongside scalar hand, elixir, tower HP, and opponent card-history features.
- **Training Runners (`python_ai/train_hackathon.py`, `python_ai/train_generalization.py`):** Support both single-deck mirror training from random weights and multi-opponent Prioritized Fictitious Self-Play (PFSP) fine-tuning.
- **Read-Only Perception (`perception/`):** Uses `windows-capture` (WGC) or lossless PNG sequences, ONNX unit detection, and deployment deduplication with zero game-memory injection or automated input in release mode.

---

## 3. Model & Training Methodology

| Property | Value | Source |
| --- | --- | --- |
| Architecture | CNN + 256-unit LSTM (`MicroRoyaleNet`) | [`python_ai/models/net.py`](python_ai/models/net.py) |
| Trainable Parameters | **1,899,992** | [`README.md`](README.md) |
| Observation Size | **13,977 floats** (21-channel grid + scalars + opponent cycle) | [`EVALUATION_GUIDE.md`](EVALUATION_GUIDE.md) |
| Action Space | 2-step masked: Card/Wait -> 612-cell placement grid (`34 × 18`) | [`python_ai/models/net.py`](python_ai/models/net.py) |
| Initialization | Random weights + BC warm-up + Recurrent PPO | [`submission/README_SUBMISSION.md`](submission/README_SUBMISSION.md) |
| Original Training Run | **250 epochs, 1,250 PPO updates, 7,994 episodes** (~14,414.5 s / ~4 h) | [`submission/README_SUBMISSION.md`](submission/README_SUBMISSION.md) |

---

## 4. Quantitative Evaluation & Verification

### 4.1 Epoch 250 Baseline Performance

All simulator metrics below are recorded in [`submission/evidence/baseline_summary.json`](submission/evidence/baseline_summary.json) and [`submission/README_SUBMISSION.md`](submission/README_SUBMISSION.md):

| Evaluation Protocol | Matches | Win Rate | Seed / Notes |
| --- | ---: | ---: | --- |
| Built-in 1.0× heuristic (mirror deck, sampled actions) | 50 | **100%** (50/50) | Training evaluation protocol |
| Built-in 1.0× heuristic (mirror deck, greedy actions) | 50 | **98.0%** (49/50) | `eval_seed = 71501` |
| Built-in 1.35× elixir heuristic (mirror deck, greedy) | 32 | **68.8%** (22/32) | Paired openings (`net_ab`) |
| `UtilityTeacher` stage 3 across 16 meta decks | 48 (3/deck) | **8.3%** (4/48) | `seed = 555001` (shows mirror specialization) |

### 4.2 Multi-Opponent Fine-Tuning (Snapshot at Epoch 255)

Continuing from Epoch 250 using 8 parallel environments (3 built-in mirror, 5 `UtilityTeacher` with PFSP-weighted sampling across 13 training decks, holding out `royal_hogs_furnace`, `graveyard_control`, and `mega_knight_ram`):
- **Mirror validation (seed 880001, 20 games):** **1.000** score
- **Held-out validation (seed 880001, 15 games):** **0.200** score overall, including **0.600** (over 5 games) against `graveyard_control`

### 4.3 Perception & Observation Injection Verification

- **Opponent-Cycle Probe (`perception/tools/check_opponent_observation.py`):** Injecting confirmed Giant and Princess plays into the Epoch 250 observation modified 4 observation features, shifted card logits by up to **2.00**, and changed the selected hand slot from **0 to 2** under an identical legal action mask.
- **Temporal Fixture (`demo.ps1 -Mode 3`):** Processed 6 sampled boards, produced 6 annotated images, executed 5 policy decisions, and emitted 1 confirmed Giant deployment event with zero input taps.
- **Inference Latency (CPU):** Measured **3.6 ms** median policy inference (191.6 ms detector, 264 ms loop) with training inactive; **17.0 ms** policy inference under active CUDA training contention.

### 4.4 Automated Test Suite Summary

Recorded in [`submission/evidence/TEST_REPORT.md`](submission/evidence/TEST_REPORT.md):
- **Perception `pytest` suite:** **482 passed, 1 skipped** (210.43 s)
- **RL & Demo `pytest` suite (`python_ai/tests/`):** **18 passed** (14.31 s — 8 demo tools, 2 match outcome, 8 opponent-cycle tests)
- **Evaluator Smoke (`seed = 20261204`):** Passed 2-match paired smoke (1/1 `UtilityTeacher` mirror win, 1/1 built-in heuristic mirror win)
- **C++ Engine Suite (`tests/`):** 715 Catch2 test cases configured in [`.github/workflows/cpp-tests.yml`](.github/workflows/cpp-tests.yml)

---

## 5. Reproducibility & Artifacts

- **Setup:** `powershell -ExecutionPolicy Bypass -File .\tools\setup_dev_env.ps1 -SkipTests` (Windows 11, Python 3.11, VS 2022 C++).
- **Replay Demo:** `powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 7 -Model original`
- **Dashboard:** `powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 5`
- **Perception Fixture:** `powershell -ExecutionPolicy Bypass -File .\demo.ps1 -Mode 3`

All upstream MIT licenses (`itzik123/ClashRoyaleAi` and `Pbatch/ClashRoyaleBuildABot`) are preserved in [`LICENSE`](LICENSE) and [`perception/clashroyalebuildabot/LICENSE.md`](perception/clashroyalebuildabot/LICENSE.md).
