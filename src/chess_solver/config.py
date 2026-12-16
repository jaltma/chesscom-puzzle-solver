"""Configuration models, engine presets, and JSON persistence."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

PresetName = Literal["turbo", "balanced", "deep", "max"]
InputMode = Literal["click", "drag"]
OrientationOverride = Literal["auto", "white", "black"]


def project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parent.parent.parent


def assets_dir() -> Path:
    """Return the `assets` directory under the project root."""
    return project_root() / "assets"


def profiles_dir() -> Path:
    """Return the directory storing piece template profiles."""
    return assets_dir() / "profiles"


def stockfish_dir() -> Path:
    """Return the directory storing Stockfish binaries."""
    return assets_dir() / "stockfish"


def default_config_path() -> Path:
    """Return the default JSON config path."""
    return assets_dir() / "config.json"


@dataclass(frozen=True)
class BoardRegion:
    """Square screen region of an 8x8 chessboard in physical pixels."""

    left: int
    top: int
    size: int

    @property
    def right(self) -> int:
        return self.left + self.size

    @property
    def bottom(self) -> int:
        return self.top + self.size

    @property
    def square_size(self) -> float:
        return self.size / 8.0


@dataclass(frozen=True)
class EnginePreset:
    """Search depth and time budget for Stockfish."""

    name: PresetName
    depth: int
    time_sec: float


ENGINE_PRESETS: dict[PresetName, EnginePreset] = {
    "turbo": EnginePreset(name="turbo", depth=14, time_sec=0.06),
    "balanced": EnginePreset(name="balanced", depth=20, time_sec=0.25),
    "deep": EnginePreset(name="deep", depth=24, time_sec=0.60),
    "max": EnginePreset(name="max", depth=28, time_sec=1.50),
}


def default_thread_count() -> int:
    """Choose a sensible default thread count for Stockfish."""
    cpus = os.cpu_count() or 4
    return min(8, max(2, cpus // 2))


def resolve_default_profile() -> str:
    """Pick `chesscom` if calibrated, otherwise fall back to `staunton`."""
    chesscom_dir = profiles_dir() / "chesscom"
    if (chesscom_dir / "wK.png").is_file() and (chesscom_dir / "bK.png").is_file():
        return "chesscom"
    return "staunton"


def find_default_stockfish_path() -> str:
    """Locate a Stockfish `.exe` in `assets/stockfish`, if present."""
    sf_dir = stockfish_dir()
    if sf_dir.exists():
        matches = sorted(sf_dir.rglob("stockfish*.exe"))
        if matches:
            return str(matches[0])
    return ""


@dataclass
class SolverConfig:
    """Runtime settings for the screen-scanning puzzle solver."""

    stockfish_path: str = field(default_factory=find_default_stockfish_path)
    profile_name: str = field(default_factory=resolve_default_profile)
    preset: PresetName = "deep"
    threads: int = field(default_factory=default_thread_count)
    hash_mb: int = 256
    input_mode: InputMode = "click"
    auto_queen_enabled: bool = False
    auto_next_puzzle: bool = True
    auto_retry_puzzle: bool = True
    auto_delay_ms: int = 350
    dry_run: bool = False
    stability_ms: int = 25
    poll_interval_ms: int = 10
    click_delay_ms: int = 25
    post_move_wait_ms: int = 60
    orientation_override: OrientationOverride = "auto"
    use_mate_pv_cache: bool = True
    locked_region: BoardRegion | None = None

    def get_engine_preset(self) -> EnginePreset:
        """Return the EnginePreset dataclass for the active preset name."""
        return ENGINE_PRESETS.get(self.preset, ENGINE_PRESETS["deep"])

    def save(self, path: Path | None = None) -> Path:
        """Persist configuration to JSON."""
        target = path or default_config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> SolverConfig:
        """Load configuration from JSON, falling back to defaults if absent."""
        target = path or default_config_path()
        if not target.is_file():
            return cls()
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()

        region_raw = raw.pop("locked_region", None)
        locked = None
        if isinstance(region_raw, dict) and {"left", "top", "size"} <= set(region_raw):
            locked = BoardRegion(
                left=int(region_raw["left"]),
                top=int(region_raw["top"]),
                size=int(region_raw["size"]),
            )

        valid_fields = {f for f in cls.__dataclass_fields__ if f != "locked_region"}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        cfg = cls(**filtered, locked_region=locked)
        if not cfg.stockfish_path or not Path(cfg.stockfish_path).is_file():
            cfg.stockfish_path = find_default_stockfish_path()
        return cfg
