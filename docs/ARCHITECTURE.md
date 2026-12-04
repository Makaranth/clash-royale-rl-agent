# System Architecture

This document describes the module boundaries, data flow, and observation/action interfaces of `clash-royale-rl-agent`.

## High-Level Data Flow

```mermaid
flowchart TD
  subgraph CppEngine["C++17 Core Engine (include/, src/)"]
    Sim["ClashRoyaleEnv\n(10 Hz tick, 132 cards, 41 Evos)"]
    Snap["snapshot() / fork()\n(7-20 us lookahead)"]
  end

  subgraph Bindings["Python Bridge (src/bindings.cpp)"]
    Pyd["clash_royale_env (.pyd / .so)"]
  end

  subgraph RLStack["Recurrent PPO Stack (python_ai/)"]
    Gym["Gymnasium Wrapper\n(13,977-float obs)"]
    Net["MicroRoyaleNet\n(CNN + 256-unit LSTM, 1.90M params)"]
    Mask["Per-Card Placement Mask\n(34 x 18 = 612 cells)"]
    Train["train_hackathon.py /\ntrain_generalization.py"]
  end

  subgraph PerceptionStack["Read-Only Vision Bridge (perception/)"]
    Cap["WGC Window Capture / PNG Frames"]
    Det["ONNX Unit & Card Detectors"]
    Trk["Unit Tracker & Deduplicator"]
    Opp["Opponent Elixir & Cycle Estimator"]
  end

  Sim <--> Pyd
  Pyd <--> Gym
  Gym --> Net --> Mask --> Pyd
  Train --> Net
  Cap --> Det --> Trk --> Opp --> Gym
```

## Module Breakdown

| Directory | Responsibility | Key Entrypoints / Files |
| --- | --- | --- |
| `include/`, `src/` | Deterministic C++17 Clash Royale battle engine & `pybind11` bindings | `src/bindings.cpp`, `CMakeLists.txt` |
| `tests/` | C++ engine correctness tests (715 Catch2 test cases) | `.github/workflows/cpp-tests.yml` |
| `python_ai/` | Gymnasium environment, `MicroRoyaleNet`, PPO training & paired evaluation | `python_ai/models/net.py`, `python_ai/train_hackathon.py`, `python_ai/tools/evaluate_final.py` |
| `perception/` | Read-only screen capture, ONNX unit/card detection, tracking & opponent cycle estimation | `perception/live/mvp_loop.py`, `perception/live/opponent_cycle.py`, `perception/tools/record_match.py` |
| `submission/` | Verified checkpoints, evaluation JSONs, training logs & screenshots | `submission/checkpoints/epoch_250.pt`, `submission/evidence/TEST_REPORT.md` |
| `web/` & `dashboard.html` | Offline HTML5 replay viewer (with Simulation View) & training/eval dashboard | `web/viewer.html`, `dashboard.html`, `demo.ps1` |

## Observation & Action Interface

- **Observation (`13,977` floats):**
  - **Spatial Grid:** 21-channel board representation covering arena dimensions (`34 × 18`).
  - **Scalar & Cycle Features:** Friendly hand card IDs, elixir, match clock, tower hitpoints, and reconstructed opponent card-play history.
- **Action Space (Hierarchical & Masked):**
  1. **Card Selection Head:** Chooses one of 4 hand slots or `wait`.
  2. **Placement Head (`612` cells):** Scores all `34 × 18` board cells, filtered by `placement_mask` computed from `ClashRoyaleEnv.is_valid_placement` (accounting for own-half rules, spells/deploy-anywhere exceptions, and freed footprints when a friendly Princess Tower is destroyed).
  3. **Value Head:** Scalar state-value estimate used for Generalized Advantage Estimation (GAE) in recurrent PPO.
