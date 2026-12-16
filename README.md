# Chess Puzzle Solver (Screen Scanner + Stockfish)

> **TERMS OF SERVICE WARNING:**
> Using automated tools, bots, or external chess engines on **Chess.com** (including live games, rated puzzles, and Puzzle Rush) is **strictly against Chess.com's Terms of Service** and can result in permanent account suspension or bans.
>
> This repository was created strictly for **university / academic research** on real-time computer vision, automated game-state extraction, and search-engine integration, as well as **offline synthetic benchmarking** (`--benchmark`). Do not use it on live accounts or against human opponents.

---

## Overview

A low-latency Windows Python application that scans your screen for an 8x8 chessboard, extracts the board state via background-invariant RGBA template matching, computes optimal moves using Stockfish, and executes moves automatically in single-shot or continuous auto-loop mode.

### Highlights

- **Per-Monitor & Theme-Agnostic Board Detection ([board_detector.py](src/chess_solver/board_detector.py))**: Uses a 3-stage cascade (2D X-junction lattice matching, directional line-grid progression, and square contour fallback) across all physical monitors, plus a manual **Select Board Area** drag-box fallback.
- **1-Click Live Calibration ([templates.py](src/chess_solver/templates.py))**: Extracts clean `64x64` RGBA sprites directly from a starting position using dual-background difference matting (`P, N, B, R`) and border-seeded flood-fill matting (`Q, K`), stripping `a-h`/`1-8` labels.
- **Background-Invariant Classifier ([piece_classifier.py](src/chess_solver/piece_classifier.py))**: Vectorized alpha-composited matching adapted dynamically to light squares, dark squares, yellow highlights, and red check highlights.
- **Game State & Highlight Inference ([game_state.py](src/chess_solver/game_state.py))**: Extracts FEN, side-to-move, board orientation, castling rights, and en passant squares, validated strictly with `python-chess`.
- **Thread-Safe Stockfish & Auto-Recovery ([engine.py](src/chess_solver/engine.py))**: Persistent UCI process with forced-mate PV caching, rejected-move exclusion (`root_moves`), and automatic engine restart on crash.
- **Smart Auto-Loop ([solver_loop.py](src/chess_solver/solver_loop.py))**: Waits for opponent setup-move highlights, prevents board-flipping mid-puzzle, auto-clicks the green **Next (`>`)** button on solved puzzles, auto-clicks the red **Retry** button with escalated search on failed puzzles, and falls back to 3-step drag input if a click fails to register.
- **DPI-Aware Win32 Mouse Control ([dpi.py](src/chess_solver/dpi.py), [input_controller.py](src/chess_solver/input_controller.py))**: Per-Monitor v2 DPI awareness with `SendInput` (`MOUSEEVENTF_VIRTUALDESK`) click and drag execution across multi-monitor setups.

---

## Installation (Windows)

### Prerequisites
- Windows 10 / 11 (x86-64)
- Python **3.11+**

### 1. Clone & Install Dependencies

Using `uv` (recommended):
```powershell
git clone https://github.com/jaltma/chesscom-puzzle-solver.git
cd chesscom-puzzle-solver
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

Or using standard `pip`:
```powershell
git clone https://github.com/jaltma/chesscom-puzzle-solver.git
cd chesscom-puzzle-solver
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

### 2. Download & Verify Stockfish
Automatically fetches the latest Windows x86-64 Stockfish release into `assets/stockfish/` and verifies `uci` -> `uciok`:
```powershell
.\.venv\Scripts\python.exe scripts\setup_stockfish.py
```

---

## Usage

### Launch the Floating Control Overlay (Default)
```powershell
.\.venv\Scripts\python.exe main.py
```

### First-Time Calibration (Recommended for Chess.com Themes)
1. In your board settings, disable piece animations (**Piece Animation: None**). Enable **Always Promote to Queen** if you want to use the **Auto-Queen** toggle.
2. Open a standard 32-piece starting board (e.g., an analysis board) unobstructed on screen.
3. Press **`F7`** (or click **Calibrate Start**) to detect the board and save your local RGBA piece profile into `assets/profiles/chesscom/`.

### Controls & Global Hotkeys
Global hotkeys remain active even while your browser window has focus:

| Hotkey | Action |
| :--- | :--- |
| `F5` | Detect & lock chessboard across monitors |
| `F6` | Solve & play a single move |
| `F7` | Re-detect starting board & calibrate piece profile |
| `F8` | Start / Stop continuous Auto-Loop |
| `Esc` | Immediate Emergency Stop |

### Overlay Settings
- **Speed Preset**:
  - `turbo`: depth `14`, `0.06s`
  - `balanced`: depth `20`, `0.25s`
  - `deep` *(default)*: depth `24`, `0.60s`
  - `max`: depth `28`, `1.50s`
- **Auto Pace**: Controls animation settle and post-move wait (`Fast 100ms`, `Normal 350ms`, `Careful 700ms`, `Slow 1200ms`).
- **Piece Profile**: Select `chesscom` (calibrated) or `staunton` (built-in fallback).
- **Input Mode**: `click` (with automatic `drag` fallback if a move fails to register) or `drag`.
- **Orientation**: `auto`, `white`, or `black`.
- **Toggles**:
  - **Dry Run**: Computes and logs moves without sending mouse clicks.
  - **Auto-Queen**: Skips clicking the promotion menu when promoting to a queen.
  - **Auto-Next**: Automatically clicks the green `>` button once a puzzle is solved.
  - **Auto-Retry**: Automatically blacklists the failed move, clicks the red Retry button, and re-searches deeper.
- **Select Board Area (Drag Box)**: Fallback fullscreen drag-overlay to lock a board region manually.

### CLI Modes
```powershell
# Headless terminal mode with global hotkeys
.\.venv\Scripts\python.exe main.py --cli --preset deep

# Scan all monitors and print board detection diagnostics
.\.venv\Scripts\python.exe main.py --diagnose

# Run the offline 20-puzzle synthetic end-to-end benchmark
.\.venv\Scripts\python.exe main.py --benchmark

# Dry-run without moving the mouse
.\.venv\Scripts\python.exe main.py --dry-run
```

---

## Architecture

```text
Physical Monitors (mss)
   └─▶ Board Detector (board_detector.py) ──▶ Locked BoardRegion + Palette
          └─▶ Stability & Setup-Highlight Gate (solver_loop.py)
                 └─▶ Vectorized Piece Classifier (piece_classifier.py)
                        └─▶ Game State / FEN / EP / Continuity (game_state.py)
                               └─▶ Stockfish + Mate PV Cache (engine.py)
                                      └─▶ Win32 SendInput Click/Drag (input_controller.py)
```

---

## Testing & Offline Benchmark

Run the unit and end-to-end test suite:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Run the offline 20-puzzle synthetic benchmark:
```powershell
.\.venv\Scripts\python.exe main.py --benchmark
```

---

## License

Licensed under the **GNU General Public License v3.0** (see [LICENSE](LICENSE)), compatible with `python-chess` and Stockfish.
