"""Compact dark-themed floating tkinter overlay and global hotkey controller."""

from __future__ import annotations

import threading
import tkinter as tk
import webbrowser
from tkinter import ttk

from pynput import keyboard

from chess_solver.config import BoardRegion, PresetName, SolverConfig
from chess_solver.solver_loop import PuzzleSolverController, SolverStatus
from chess_solver.templates import list_profiles


class HotkeyManager:
    """Global hotkey listener (F5-F8, Esc) active even when browser has focus."""

    def __init__(self, controller: PuzzleSolverController) -> None:
        self.controller = controller
        self._listener: keyboard.GlobalHotKeys | None = None

    def start(self) -> None:
        if self._listener is not None:
            return

        def _toggle_auto() -> None:
            if self.controller.get_status().auto_running:
                self.controller.stop_auto_loop()
            else:
                self.controller.start_auto_loop()

        def _bg(fn) -> None:
            threading.Thread(target=fn, daemon=True).start()

        def _calibrate() -> None:
            try:
                self.controller.calibrate_from_screen("chesscom")
            except Exception:
                pass

        mapping = {
            "<f5>": lambda: _bg(self.controller.detect_board_on_screen),
            "<f6>": lambda: _bg(self.controller.solve_once),
            "<f7>": lambda: _bg(_calibrate),
            "<f8>": _toggle_auto,
            "<esc>": self.controller.stop_auto_loop,
        }
        self._listener = keyboard.GlobalHotKeys(mapping)
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None


class SolverOverlayApp:
    """Floating dark control panel for the Chess.com Puzzle Solver."""

    BG = "#16191e"
    CARD = "#20252d"
    ACCENT = "#769656"
    ACCENT_HOVER = "#86a863"
    DANGER = "#c0392b"
    TEXT = "#eef1f4"
    MUTED = "#9aa3af"

    def __init__(self, config: SolverConfig | None = None) -> None:
        self.root = tk.Tk()
        self.root.title("Chess Puzzle Solver")
        self.root.configure(bg=self.BG)
        self.root.resizable(False, False)

        self._topmost_var = tk.BooleanVar(value=True)
        self.root.attributes("-topmost", True)

        self.controller = PuzzleSolverController(
            config=config,
            on_status_change=self._schedule_status_refresh,
        )
        self.hotkeys = HotkeyManager(self.controller)

        self._build_ui()
        self._place_top_right()
        self._refresh_from_status(self.controller.get_status())

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _place_top_right(self) -> None:
        self.root.update_idletasks()
        win_w = 340
        win_h = self.root.winfo_reqheight()
        scr_w = self.root.winfo_screenwidth()
        x = max(12, scr_w - win_w - 20)
        y = 20
        self.root.geometry(f"{win_w}x{win_h}+{x}+{y}")

    def _build_ui(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Dark.TCombobox",
            fieldbackground=self.CARD,
            background=self.CARD,
            foreground=self.TEXT,
            arrowcolor=self.TEXT,
            borderwidth=0,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", self.CARD)],
            foreground=[("readonly", self.TEXT)],
            selectbackground=[("readonly", self.CARD)],
            selectforeground=[("readonly", self.TEXT)],
        )
        self.root.option_add("*TCombobox*Listbox*Background", self.CARD)
        self.root.option_add("*TCombobox*Listbox*Foreground", self.TEXT)
        self.root.option_add("*TCombobox*Listbox*selectBackground", self.ACCENT)
        self.root.option_add("*TCombobox*Listbox*selectForeground", "#ffffff")

        outer = tk.Frame(self.root, bg=self.BG, padx=12, pady=10)
        outer.pack(fill="both", expand=True)

        # Header
        hdr = tk.Frame(outer, bg=self.BG)
        hdr.pack(fill="x", pady=(0, 8))
        tk.Label(
            hdr,
            text="CHESS PUZZLE SOLVER",
            font=("Segoe UI", 10, "bold"),
            fg=self.ACCENT_HOVER,
            bg=self.BG,
        ).pack(side="left")

        tk.Checkbutton(
            hdr,
            text="On Top",
            variable=self._topmost_var,
            command=lambda: self.root.attributes("-topmost", self._topmost_var.get()),
            bg=self.BG,
            fg=self.MUTED,
            selectcolor=self.CARD,
            activebackground=self.BG,
            activeforeground=self.TEXT,
            font=("Segoe UI", 8),
        ).pack(side="right")

        # Status card
        status_card = tk.Frame(outer, bg=self.CARD, padx=10, pady=8)
        status_card.pack(fill="x", pady=(0, 8))

        self._status_lbl = tk.Label(
            status_card,
            text="Idle",
            font=("Segoe UI", 10, "bold"),
            fg=self.TEXT,
            bg=self.CARD,
            anchor="w",
            wraplength=310,
            justify="left",
        )
        self._status_lbl.pack(fill="x")

        self._board_lbl = tk.Label(
            status_card,
            text="Board: Not locked",
            font=("Segoe UI", 8),
            fg=self.MUTED,
            bg=self.CARD,
            anchor="w",
        )
        self._board_lbl.pack(fill="x", pady=(2, 0))

        self._move_lbl = tk.Label(
            status_card,
            text="Move: -  |  Eval: -  |  Solved: 0",
            font=("Segoe UI", 9),
            fg=self.TEXT,
            bg=self.CARD,
            anchor="w",
        )
        self._move_lbl.pack(fill="x", pady=(4, 0))

        self._timing_lbl = tk.Label(
            status_card,
            text="Cap: -  Vis: -  Eng: -  Tot: -",
            font=("Consolas", 8),
            fg=self.MUTED,
            bg=self.CARD,
            anchor="w",
        )
        self._timing_lbl.pack(fill="x", pady=(2, 0))

        # Calibration helper banner (shown when using uncalibrated fallback profile)
        self._cal_banner = tk.Frame(outer, bg="#3a2e16", padx=8, pady=6)
        tk.Label(
            self._cal_banner,
            text="1-time setup: open chess.com/analysis & click Calibrate (F7)",
            font=("Segoe UI", 8, "bold"),
            fg="#fcd34d",
            bg="#3a2e16",
            anchor="w",
            wraplength=215,
            justify="left",
        ).pack(side="left", fill="x", expand=True)
        tk.Button(
            self._cal_banner,
            text="Open Analysis",
            command=lambda: webbrowser.open("https://www.chess.com/analysis"),
            bg="#5c471f",
            fg="#fef3c7",
            activebackground="#705726",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 7, "bold"),
            padx=6,
            pady=3,
        ).pack(side="right", padx=(6, 0))
        self._banner_visible = False

        # Action buttons
        self._btns_frame = tk.Frame(outer, bg=self.BG)
        btns = self._btns_frame
        btns.pack(fill="x", pady=(0, 8))
        btns.columnconfigure(0, weight=1)
        btns.columnconfigure(1, weight=1)

        self._btn_detect = tk.Button(
            btns,
            text="Detect Board (F5)",
            command=self._on_detect,
            bg=self.CARD,
            fg=self.TEXT,
            activebackground="#2c333d",
            activeforeground=self.TEXT,
            relief="flat",
            font=("Segoe UI", 9),
            pady=5,
        )
        self._btn_detect.grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=(0, 4))

        self._btn_calibrate = tk.Button(
            btns,
            text="Calibrate Start (F7)",
            command=self._on_calibrate,
            bg=self.CARD,
            fg=self.TEXT,
            activebackground="#2c333d",
            activeforeground=self.TEXT,
            relief="flat",
            font=("Segoe UI", 9),
            pady=5,
        )
        self._btn_calibrate.grid(row=0, column=1, sticky="ew", padx=(4, 0), pady=(0, 4))

        self._btn_once = tk.Button(
            btns,
            text="Solve Move (F6)",
            command=self._on_solve_once,
            bg="#2b4c7e",
            fg=self.TEXT,
            activebackground="#355d99",
            activeforeground=self.TEXT,
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            pady=6,
        )
        self._btn_once.grid(row=1, column=0, sticky="ew", padx=(0, 4))

        self._btn_auto = tk.Button(
            btns,
            text="Start Auto (F8)",
            command=self._on_toggle_auto,
            bg=self.ACCENT,
            fg="#ffffff",
            activebackground=self.ACCENT_HOVER,
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            pady=6,
        )
        self._btn_auto.grid(row=1, column=1, sticky="ew", padx=(4, 0))

        self._btn_select_area = tk.Button(
            btns,
            text="Select Board Area (Drag Box)",
            command=self._on_select_area,
            bg=self.CARD,
            fg=self.MUTED,
            activebackground="#2c333d",
            activeforeground=self.TEXT,
            relief="flat",
            font=("Segoe UI", 8),
            pady=4,
        )
        self._btn_select_area.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(4, 0))

        # Settings card
        cfg_card = tk.Frame(outer, bg=self.CARD, padx=10, pady=8)
        cfg_card.pack(fill="x", pady=(0, 6))
        cfg_card.columnconfigure(1, weight=1)

        cfg = self.controller.config
        self._preset_var = tk.StringVar(value=cfg.preset)
        self._profile_var = tk.StringVar(value=cfg.profile_name)
        self._mode_var = tk.StringVar(value=cfg.input_mode)
        self._orient_var = tk.StringVar(value=cfg.orientation_override)
        self._pace_map = {
            "Fast (100ms)": 100,
            "Normal (350ms)": 350,
            "Careful (700ms)": 700,
            "Slow (1200ms)": 1200,
        }
        closest_pace = min(
            self._pace_map.items(),
            key=lambda kv: abs(kv[1] - cfg.auto_delay_ms),
        )[0]
        self._pace_var = tk.StringVar(value=closest_pace)
        self._dry_var = tk.BooleanVar(value=cfg.dry_run)
        self._auto_queen_var = tk.BooleanVar(value=cfg.auto_queen_enabled)
        self._auto_next_var = tk.BooleanVar(value=cfg.auto_next_puzzle)
        self._auto_retry_var = tk.BooleanVar(value=cfg.auto_retry_puzzle)

        def add_combo(row: int, label: str, var: tk.StringVar, values: list[str], cb) -> ttk.Combobox:
            tk.Label(
                cfg_card, text=label, font=("Segoe UI", 8), fg=self.MUTED, bg=self.CARD
            ).grid(row=row, column=0, sticky="w", pady=2)
            box = ttk.Combobox(
                cfg_card,
                textvariable=var,
                values=values,
                state="readonly",
                style="Dark.TCombobox",
                font=("Segoe UI", 8),
            )
            box.grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=2)
            box.bind("<<ComboboxSelected>>", cb)
            return box

        add_combo(
            0,
            "Speed Preset",
            self._preset_var,
            ["turbo", "balanced", "deep", "max"],
            self._apply_settings,
        )
        add_combo(
            1,
            "Auto Pace",
            self._pace_var,
            list(self._pace_map.keys()),
            self._apply_settings,
        )
        self._profile_box = add_combo(
            2,
            "Piece Profile",
            self._profile_var,
            list_profiles(),
            self._on_profile_selected,
        )
        add_combo(
            3,
            "Input Mode",
            self._mode_var,
            ["click", "drag"],
            self._apply_settings,
        )
        add_combo(
            4,
            "Orientation",
            self._orient_var,
            ["auto", "white", "black"],
            self._apply_settings,
        )

        toggles1 = tk.Frame(cfg_card, bg=self.CARD)
        toggles1.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        tk.Checkbutton(
            toggles1,
            text="Dry Run (no clicks)",
            variable=self._dry_var,
            command=self._apply_settings,
            bg=self.CARD,
            fg=self.TEXT,
            selectcolor=self.BG,
            activebackground=self.CARD,
            activeforeground=self.TEXT,
            font=("Segoe UI", 8),
        ).pack(side="left")

        tk.Checkbutton(
            toggles1,
            text="Auto-Queen",
            variable=self._auto_queen_var,
            command=self._apply_settings,
            bg=self.CARD,
            fg=self.TEXT,
            selectcolor=self.BG,
            activebackground=self.CARD,
            activeforeground=self.TEXT,
            font=("Segoe UI", 8),
        ).pack(side="right")

        toggles2 = tk.Frame(cfg_card, bg=self.CARD)
        toggles2.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        tk.Checkbutton(
            toggles2,
            text="Auto-Next (green >)",
            variable=self._auto_next_var,
            command=self._apply_settings,
            bg=self.CARD,
            fg=self.TEXT,
            selectcolor=self.BG,
            activebackground=self.CARD,
            activeforeground=self.TEXT,
            font=("Segoe UI", 8),
        ).pack(side="left")

        tk.Checkbutton(
            toggles2,
            text="Auto-Retry (red)",
            variable=self._auto_retry_var,
            command=self._apply_settings,
            bg=self.CARD,
            fg=self.TEXT,
            selectcolor=self.BG,
            activebackground=self.CARD,
            activeforeground=self.TEXT,
            font=("Segoe UI", 8),
        ).pack(side="right")

        tk.Label(
            outer,
            text="Emergency Stop: Esc  |  Hotkeys work while browser is focused",
            font=("Segoe UI", 7),
            fg=self.MUTED,
            bg=self.BG,
        ).pack(fill="x")

    def _apply_settings(self, _event=None) -> None:
        cfg = self.controller.config
        cfg.preset = self._preset_var.get()  # type: ignore[assignment]
        cfg.auto_delay_ms = self._pace_map.get(self._pace_var.get(), 350)
        cfg.input_mode = self._mode_var.get()  # type: ignore[assignment]
        cfg.orientation_override = self._orient_var.get()  # type: ignore[assignment]
        cfg.dry_run = self._dry_var.get()
        cfg.auto_queen_enabled = self._auto_queen_var.get()
        cfg.auto_next_puzzle = self._auto_next_var.get()
        cfg.auto_retry_puzzle = self._auto_retry_var.get()
        cfg.save()

    def _on_profile_selected(self, _event=None) -> None:
        self.controller.set_profile(self._profile_var.get())
        self.controller.config.save()

    def _on_detect(self) -> None:
        threading.Thread(target=self.controller.detect_board_on_screen, daemon=True).start()

    def _on_select_area(self) -> None:
        """Open a translucent virtual-desktop overlay to drag-select the chessboard."""
        mon = self.controller._capturer.list_monitors()[0]
        vx, vy = int(mon["left"]), int(mon["top"])
        vw, vh = int(mon["width"]), int(mon["height"])

        overlay = tk.Toplevel(self.root)
        overlay.overrideredirect(True)
        overlay.attributes("-topmost", True)
        overlay.attributes("-alpha", 0.28)
        overlay.configure(bg="#000000", cursor="crosshair")
        overlay.geometry(f"{vw}x{vh}+{vx}+{vy}")

        canvas = tk.Canvas(overlay, bg="#000000", highlightthickness=0)
        canvas.pack(fill="both", expand=True)

        state = {"sx": 0, "sy": 0, "rect": None}

        def on_down(event) -> None:
            state["sx"] = event.x
            state["sy"] = event.y
            if state["rect"] is not None:
                canvas.delete(state["rect"])
            state["rect"] = canvas.create_rectangle(
                event.x, event.y, event.x, event.y, outline="#86a863", width=3
            )

        def on_drag(event) -> None:
            if state["rect"] is not None:
                canvas.coords(state["rect"], state["sx"], state["sy"], event.x, event.y)

        def on_up(event) -> None:
            x0 = min(state["sx"], event.x) + vx
            y0 = min(state["sy"], event.y) + vy
            w = abs(event.x - state["sx"])
            h = abs(event.y - state["sy"])
            overlay.destroy()
            if w >= 120 and h >= 120:
                size = int(round(0.5 * (w + h)))
                region = BoardRegion(left=x0, top=y0, size=size)
                threading.Thread(
                    target=self.controller.set_manual_region,
                    args=(region,),
                    daemon=True,
                ).start()

        def on_cancel(_event=None) -> None:
            overlay.destroy()

        canvas.bind("<ButtonPress-1>", on_down)
        canvas.bind("<B1-Motion>", on_drag)
        canvas.bind("<ButtonRelease-1>", on_up)
        overlay.bind("<Escape>", on_cancel)
        overlay.focus_force()

    def _on_calibrate(self) -> None:
        def _run() -> None:
            try:
                self.controller.calibrate_from_screen("chesscom")
                self.root.after(0, self._reload_profiles_list)
            except Exception as exc:
                msg = str(exc)
                self.root.after(0, lambda m=msg: self._status_lbl.config(text=m))

        threading.Thread(target=_run, daemon=True).start()

    def _reload_profiles_list(self) -> None:
        profiles = list_profiles()
        self._profile_box.configure(values=profiles)
        self._profile_var.set(self.controller.config.profile_name)

    def _sync_calibration_banner(self, profile_name: str) -> None:
        should_show = profile_name == "staunton"
        if should_show and not self._banner_visible:
            self._cal_banner.pack(before=self._btns_frame, fill="x", pady=(0, 8))
            self._banner_visible = True
            self._btn_calibrate.config(bg="#7c5c1e", fg="#fef3c7")
            self.root.update_idletasks()
            self.root.geometry(f"340x{self.root.winfo_reqheight()}")
        elif not should_show and self._banner_visible:
            self._cal_banner.pack_forget()
            self._banner_visible = False
            self._btn_calibrate.config(bg=self.CARD, fg=self.TEXT)
            self.root.update_idletasks()
            self.root.geometry(f"340x{self.root.winfo_reqheight()}")

    def _on_solve_once(self) -> None:
        threading.Thread(target=self.controller.solve_once, daemon=True).start()

    def _on_toggle_auto(self) -> None:
        if self.controller.get_status().auto_running:
            self.controller.stop_auto_loop()
        else:
            self.controller.start_auto_loop()

    def _schedule_status_refresh(self, status: SolverStatus) -> None:
        try:
            self.root.after(0, lambda s=status: self._refresh_from_status(s))
        except Exception:
            pass

    def _refresh_from_status(self, status: SolverStatus) -> None:
        self._sync_calibration_banner(status.profile_name)
        if status.profile_name in self._profile_box["values"] or status.profile_name != self._profile_var.get():
            self._reload_profiles_list()
        self._status_lbl.config(text=status.state_label)
        if status.locked_region is not None:
            r = status.locked_region
            self._board_lbl.config(
                text=f"Board: {r.size}x{r.size} @ ({r.left}, {r.top}) | Profile: {status.profile_name}"
            )
        else:
            self._board_lbl.config(text=f"Board: Not locked | Profile: {status.profile_name}")

        self._move_lbl.config(
            text=(
                f"Move: {status.last_move_san}  |  Eval: {status.last_eval}  |  "
                f"Solved: {status.moves_played}"
            )
        )
        t = status.last_timing
        self._timing_lbl.config(
            text=(
                f"Cap:{t.capture_ms:4.1f} Vis:{t.vision_ms:4.1f} "
                f"Eng:{t.engine_ms:5.1f} Tot:{t.total_ms:5.1f} ms"
            )
        )

        if status.auto_running:
            self._btn_auto.config(text="Stop Auto (F8)", bg=self.DANGER, activebackground="#d64535")
        else:
            self._btn_auto.config(
                text="Start Auto (F8)", bg=self.ACCENT, activebackground=self.ACCENT_HOVER
            )

    def _on_close(self) -> None:
        self.hotkeys.stop()
        self.controller.config.save()
        self.controller.close()
        self.root.destroy()

    def run(self) -> None:
        """Start global hotkeys and the tkinter event loop."""
        self.hotkeys.start()
        self.root.mainloop()
