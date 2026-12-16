"""Entry point for Chess.com Puzzle Solver (GUI, CLI, setup, benchmark)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow running `python main.py` directly without installing the package
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from chess_solver.dpi import enable_dpi_awareness  # noqa: E402


def _run_cli(config) -> int:
    from chess_solver.gui import HotkeyManager
    from chess_solver.solver_loop import PuzzleSolverController, SolverStatus

    def on_status(status: SolverStatus) -> None:
        t = status.last_timing
        print(
            f"[{status.state_label}] move={status.last_move_san} "
            f"eval={status.last_eval} solved={status.moves_played} "
            f"tot={t.total_ms:.1f}ms (cap={t.capture_ms:.1f}, vis={t.vision_ms:.1f}, eng={t.engine_ms:.1f})"
        )

    controller = PuzzleSolverController(config=config, on_status_change=on_status)
    hotkeys = HotkeyManager(controller)
    hotkeys.start()

    print("Chess Puzzle Solver (CLI mode)")
    print("  F5: Detect & Lock Board")
    print("  F6: Solve Single Move")
    print("  F7: Calibrate from Starting Board")
    print("  F8: Toggle Auto-Loop")
    print("  Esc: Emergency Stop")
    print("Press Ctrl+C to exit.")

    try:
        while True:
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        hotkeys.stop()
        config.save()
        controller.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    enable_dpi_awareness()

    parser = argparse.ArgumentParser(description="High-speed Chess.com puzzle solver.")
    parser.add_argument("--cli", action="store_true", help="Run headless CLI with hotkeys.")
    parser.add_argument("--setup", action="store_true", help="Download and verify Stockfish.")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run offline 20-puzzle synthetic end-to-end benchmark.",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Scan all monitors and print board detection diagnostics.",
    )
    parser.add_argument(
        "--preset",
        choices=["turbo", "balanced", "deep", "max"],
        default=None,
        help="Override Stockfish speed/depth preset.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Solve without clicking.")
    parser.add_argument("--profile", type=str, default=None, help="Override piece profile.")
    args = parser.parse_args(argv)

    if args.setup:
        root_dir = Path(__file__).resolve().parent
        sys.path.insert(0, str(root_dir))
        from scripts.setup_stockfish import download_stockfish

        exe = download_stockfish()
        print(f"Stockfish ready (uciok): {exe}")
        return 0

    from chess_solver.config import SolverConfig

    config = SolverConfig.load()
    if args.preset is not None:
        config.preset = args.preset
    if args.dry_run:
        config.dry_run = True
    if args.profile is not None:
        config.profile_name = args.profile

    if args.diagnose:
        from chess_solver.board_detector import count_x_junction_peaks, detect_board
        from chess_solver.screen import ScreenCapturer

        capturer = ScreenCapturer()
        try:
            captures = capturer.grab_monitors()
            print(f"Scanning {len(captures)} monitor(s)...")
            found_any = False
            for idx, (img_rgb, off_x, off_y) in enumerate(captures, start=1):
                h, w, _ = img_rgb.shape
                peaks = count_x_junction_peaks(img_rgb)
                det = detect_board(img_rgb, offset_x=off_x, offset_y=off_y)
                print(
                    f"Monitor {idx}: {w}x{h} @ ({off_x}, {off_y}) | "
                    f"X-junction peaks={peaks}"
                )
                if det is not None:
                    found_any = True
                    r = det.region
                    lc = [int(round(v)) for v in det.palette.light_color]
                    dc = [int(round(v)) for v in det.palette.dark_color]
                    print(
                        f"  -> DETECTED: {r.size}x{r.size} @ ({r.left}, {r.top}) | "
                        f"conf={det.confidence:.3f} | light={lc} dark={dc}"
                    )
                else:
                    print("  -> No board detected on this monitor.")
            if not found_any:
                print("Tip: ensure an 8x8 chessboard is unobstructed on screen, or use 'Select Board Area' in the GUI.")
        finally:
            capturer.close()
        return 0

    if args.benchmark:
        from chess_solver.benchmark import print_benchmark_report, run_synthetic_benchmark
        from chess_solver.config import ENGINE_PRESETS

        bench_preset = (
            ENGINE_PRESETS[args.preset]
            if args.preset is not None
            else ENGINE_PRESETS["turbo"]
        )
        report = run_synthetic_benchmark(
            stockfish_path=config.stockfish_path,
            preset=bench_preset,
        )
        print_benchmark_report(report)
        return 0 if report.fen_accuracy == 1.0 and report.solved_count >= 19 else 1

    if args.cli:
        return _run_cli(config)

    from chess_solver.gui import SolverOverlayApp

    app = SolverOverlayApp(config=config)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
