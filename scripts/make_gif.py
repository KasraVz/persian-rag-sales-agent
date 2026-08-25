#!/usr/bin/env python3
"""
Build docs/img/demo.gif — the animated chat demo, ending on a refusal.

    python -m uvicorn app.main:app --port 8000 &
    pip install Pillow          # dev-only, NOT a project dependency
    python scripts/make_gif.py

How it works: the chat page accepts `?demo=fast&steps=N`, which plays exactly
the first N scripted questions and stops. So each frame is a real render of the
real app at a real point in the conversation — not a mock-up — and the sequence
is deterministic and reproducible.

Pillow is imported here and nowhere else in the repo. Generating the artwork for
a README is a maintainer's job, not a runtime dependency users should install.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
]

WIDTH, HEIGHT = 1180, 1000
# Frame 0 is the empty chat, then one frame per exchange. The last two are the
# out-of-scope refusals — they get a longer hold because they are the point.
STEPS = list(range(0, 8))
HOLD_MS = {0: 900, 6: 2600, 7: 3600}
DEFAULT_HOLD_MS = 2000
SCALE = 0.62  # 1180 → 732px wide, a sane size for a README


def find_chrome() -> str:
    for candidate in CHROME_CANDIDATES:
        if candidate.startswith("/") and Path(candidate).is_file():
            return candidate
        found = shutil.which(candidate)
        if found:
            return found
    sys.exit("Chrome/Chromium not found. Set it in CHROME_CANDIDATES.")


def app_is_up(base: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base}/api/health", timeout=3) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


def capture(chrome: str, base: str, steps: int, target: Path, settle: int = 14) -> bool:
    """One frame. Chrome sometimes will not exit after writing, so poll and kill."""
    target.unlink(missing_ok=True)
    profile = Path(tempfile.mkdtemp())
    url = f"{base}/?demo=fast&steps={steps}"
    process = subprocess.Popen(
        [
            chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
            "--hide-scrollbars", f"--user-data-dir={profile}",
            f"--window-size={WIDTH},{HEIGHT}",
            "--run-all-compositor-stages-before-draw",
            f"--virtual-time-budget={settle * 1000}",
            f"--screenshot={target}", url,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(settle + 25):
        if target.is_file() and target.stat().st_size > 0:
            break
        time.sleep(1)
    time.sleep(1)
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
    shutil.rmtree(profile, ignore_errors=True)
    return target.is_file() and target.stat().st_size > 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--keep-frames", action="store_true")
    args = parser.parse_args()

    try:
        from PIL import Image
    except ImportError:
        sys.exit("Pillow is required for this script only:  pip install Pillow")

    if not app_is_up(args.base):
        sys.exit(f"The app is not running at {args.base}")

    chrome = find_chrome()
    OUT.mkdir(parents=True, exist_ok=True)
    frames_dir = OUT / "_frames"
    frames_dir.mkdir(exist_ok=True)

    print(f"capturing {len(STEPS)} frames from {args.base}")
    paths: list[Path] = []
    for step in STEPS:
        path = frames_dir / f"frame-{step:02d}.png"
        if not capture(chrome, args.base, step, path):
            sys.exit(f"failed to capture frame {step}")
        print(f"  frame {step}  {path.stat().st_size // 1024}K")
        paths.append(path)

    images = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        image = image.resize(
            (int(image.width * SCALE), int(image.height * SCALE)), Image.LANCZOS
        )
        # A flat UI palettises cleanly; 128 colours keeps the file small without
        # visible banding on the card backgrounds.
        images.append(image.convert("P", palette=Image.ADAPTIVE, colors=128))

    durations = [HOLD_MS.get(step, DEFAULT_HOLD_MS) for step in STEPS]
    gif = OUT / "demo.gif"
    images[0].save(
        gif,
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=2,
    )

    if not args.keep_frames:
        shutil.rmtree(frames_dir, ignore_errors=True)

    size = gif.stat().st_size
    print(f"\n{gif.relative_to(ROOT)}  {size // 1024}K  "
          f"{images[0].width}x{images[0].height}  {len(images)} frames")
    if size > 8 * 1024 * 1024:
        print("  ⚠ over 8MB — GitHub will be slow to render it. Lower SCALE or colors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
