"""Capture real CLI stdout and render a terminal replay GIF and MP4.

Runs each CLI command for real, records stdout, exit code, and measured wall
time into docs/video/manifest.json, renders crisp terminal frames via Pillow,
and encodes docs/video/demo.gif (two-pass palette) and docs/video/demo.mp4
via ffmpeg. Never fabricates terminal output.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = REPO_ROOT / "docs" / "video"

COMMANDS: list[tuple[str, list[str]]] = [
    (
        "Default retail regime (7.66% stockouts): naive wins observed RMSE, loses $110.9k",
        [
            sys.executable,
            "-m",
            "stockout_censored_demand.cli",
            "compare",
            "--policy",
            "config/default_policy.yaml",
        ],
    ),
    (
        "Near-zero stockout regime (0.01%): imputation loses and returns exit code 2",
        [
            sys.executable,
            "-m",
            "stockout_censored_demand.cli",
            "compare",
            "--policy",
            "config/default_policy.yaml",
            "--stockout-pressure",
            "0.0",
        ],
    ),
]


def _render_frame(title: str, cmd_str: str, lines: list[str], exit_code: int | None) -> Image.Image:
    img = Image.new("RGB", (980, 520), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 980, 36], fill=(30, 41, 59))
    draw.ellipse([16, 12, 28, 24], fill=(239, 68, 68))
    draw.ellipse([36, 12, 48, 24], fill=(245, 158, 11))
    draw.ellipse([56, 12, 68, 24], fill=(34, 197, 94))

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 14)
        font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 14)
    except OSError:
        font = font_b = ImageFont.load_default()

    draw.text((88, 10), f"stockout-censored-demand | {title}", fill=(203, 213, 225), font=font_b)
    draw.text((22, 52), f"$ {cmd_str}", fill=(56, 189, 248), font=font_b)

    y = 84
    for line in lines[:22]:
        color = (226, 232, 240)
        if "IMPROVED" in line:
            color = (52, 211, 153)
        elif "NO_IMPROVEMENT" in line:
            color = (248, 113, 113)
        elif "Observed RMSE" in line:
            color = (251, 191, 36)
        draw.text((22, y), line[:108], fill=color, font=font)
        y += 19

    if exit_code is not None:
        badge_color = (52, 211, 153) if exit_code == 0 else (248, 113, 113)
        draw.text((22, 486), f"[exit code: {exit_code}]", fill=badge_color, font=font_b)
    return img


def main() -> int:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")

    # Warm Python import before measuring wall times
    subprocess.run(
        [sys.executable, "-c", "import stockout_censored_demand"],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )

    manifest_entries: list[dict[str, object]] = []
    frames: list[Image.Image] = []

    for title, cmd in COMMANDS:
        t0 = time.monotonic()
        proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        elapsed = round(time.monotonic() - t0, 3)
        display_cmd = "python3 " + " ".join(cmd[1:])
        out_lines = proc.stdout.strip().splitlines()
        manifest_entries.append(
            {
                "title": title,
                "command": display_cmd,
                "exit_code": proc.returncode,
                "wall_time_sec": elapsed,
                "stdout_lines": len(out_lines),
            }
        )
        # Progressive reveal frames paced by output lines
        frames.append(_render_frame(title, display_cmd, [], None))
        for step in range(4, len(out_lines) + 1, 3):
            frames.append(_render_frame(title, display_cmd, out_lines[:step], None))
        final_frame = _render_frame(title, display_cmd, out_lines, proc.returncode)
        for _ in range(10):
            frames.append(final_frame)

    (VIDEO_DIR / "manifest.json").write_text(
        json.dumps({"segments": manifest_entries}, indent=2), encoding="utf-8"
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for idx, frame in enumerate(frames):
            frame.save(tmp_path / f"frame_{idx:04d}.png")

        mp4_path = VIDEO_DIR / "demo.mp4"
        gif_path = VIDEO_DIR / "demo.gif"
        palette_path = tmp_path / "palette.png"

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                "4",
                "-i",
                str(tmp_path / "frame_%04d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(mp4_path),
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(mp4_path),
                "-vf",
                "fps=4,scale=840:-1:flags=lanczos,palettegen",
                str(palette_path),
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(mp4_path),
                "-i",
                str(palette_path),
                "-lavfi",
                "fps=4,scale=840:-1:flags=lanczos[x];[x][1:v]paletteuse",
                str(gif_path),
            ],
            check=True,
            capture_output=True,
        )

    print(f"[record_demo] Wrote demo.gif ({gif_path.stat().st_size // 1024} KB) and demo.mp4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
