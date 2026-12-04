# Security & Responsible Use Policy

## Read-Only Perception Design

The perception pipeline in `perception/` is designed strictly for **read-only** observation and offline analysis:

- **No Memory Injection:** The capture layer uses Windows Graphics Capture (`windows-capture`) or pre-recorded PNG frames. It never reads or patches game process memory.
- **No Automated Input in Release Mode:** Release demo and recording scripts (`demo.ps1`, `record_battle.ps1`, `perception/live/mvp_loop.py`) instantiate zero input/tap backends. All autonomous RL gameplay executes inside the local deterministic C++ simulator (`ClashRoyaleEnv`).
- **Local-Only Artifacts:** Raw screen recordings and account identifiers remain local and are excluded from version control via `.gitignore`.

## Reporting a Vulnerability

If you discover a security or privacy issue in this repository, please open a private security advisory or an issue on GitHub without including sensitive personal data or credentials.
