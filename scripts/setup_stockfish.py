"""Automated Stockfish downloader and verifier for Windows x86-64."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

GITHUB_LATEST_API = "https://api.github.com/repos/official-stockfish/Stockfish/releases/latest"
USER_AGENT = "chess-puzzle-solver"

ASSET_PRIORITIES = [
    "windows-x86-64-universal",
    "windows-x86-64-avx2",
    "windows-x86-64-sse41-popcnt",
    "windows-x86-64",
]


def default_stockfish_dir() -> Path:
    """Return the default directory where Stockfish binaries are stored."""
    return Path(__file__).resolve().parent.parent / "assets" / "stockfish"


def verify_stockfish_binary(exe_path: Path, timeout_sec: float = 5.0) -> bool:
    """Launch Stockfish and verify it responds to `uci` with `uciok`."""
    if not exe_path.is_file():
        return False
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        proc = subprocess.run(
            [str(exe_path)],
            input="uci\nquit\n",
            text=True,
            capture_output=True,
            timeout=timeout_sec,
            creationflags=creationflags,
            cwd=str(exe_path.parent),
        )
        return proc.returncode == 0 and "uciok" in proc.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def find_existing_stockfish(target_dir: Path) -> Path | None:
    """Locate a working Stockfish executable inside `target_dir`."""
    if not target_dir.exists():
        return None
    candidates = sorted(target_dir.rglob("stockfish*.exe"))
    for candidate in candidates:
        if verify_stockfish_binary(candidate):
            return candidate
    return None


def _select_windows_asset(assets: list[dict]) -> dict:
    """Pick the highest-priority Windows x86-64 zip asset from a GitHub release."""
    zip_assets = [
        asset
        for asset in assets
        if asset.get("name", "").lower().endswith(".zip")
    ]
    for pattern in ASSET_PRIORITIES:
        for asset in zip_assets:
            if pattern in asset["name"].lower():
                return asset
    raise RuntimeError(
        "No Windows x86-64 Stockfish zip asset found in latest GitHub release."
    )


def download_stockfish(target_dir: Path | None = None, force: bool = False) -> Path:
    """Download, extract, and verify the latest Stockfish binary.

    Idempotent unless `force=True`. Returns the path to the `.exe`.
    """
    dest_dir = Path(target_dir) if target_dir is not None else default_stockfish_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)

    if not force:
        existing = find_existing_stockfish(dest_dir)
        if existing is not None:
            return existing

    req = urllib.request.Request(
        GITHUB_LATEST_API,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        release = json.loads(resp.read().decode("utf-8"))

    asset = _select_windows_asset(release.get("assets", []))
    asset_name = asset["name"]
    download_url = asset["browser_download_url"]
    zip_path = dest_dir / asset_name

    dl_req = urllib.request.Request(download_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(dl_req, timeout=120) as resp, open(zip_path, "wb") as out:
        shutil.copyfileobj(resp, out)

    extract_dir = dest_dir / "_extracted"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    exe_candidates = sorted(extract_dir.rglob("*.exe"))
    if not exe_candidates:
        raise RuntimeError(f"No .exe found inside {asset_name}")

    # Prefer a stockfish*.exe binary if multiple exist.
    chosen_exe = next(
        (p for p in exe_candidates if "stockfish" in p.name.lower()),
        exe_candidates[0],
    )
    final_exe = dest_dir / chosen_exe.name
    shutil.copy2(chosen_exe, final_exe)

    # Copy any bundled .nnue files alongside the executable.
    for nnue in extract_dir.rglob("*.nnue"):
        shutil.copy2(nnue, dest_dir / nnue.name)

    # Clean up temporary archive and extraction staging directory.
    shutil.rmtree(extract_dir, ignore_errors=True)
    try:
        zip_path.unlink(missing_ok=True)
    except OSError:
        pass

    if not verify_stockfish_binary(final_exe):
        raise RuntimeError(f"Downloaded Stockfish binary failed UCI verification: {final_exe}")

    return final_exe


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify Stockfish.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=default_stockfish_dir(),
        help="Target directory for Stockfish binary.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if a working Stockfish binary already exists.",
    )
    args = parser.parse_args()

    exe_path = download_stockfish(target_dir=args.dir, force=args.force)
    print(f"Stockfish ready (uciok): {exe_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
