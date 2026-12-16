"""Build the B/C/D Sun comparison and cropped playback exports."""

from __future__ import annotations

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from .mars_quadtree import ORIGIN, SIZE
from .render import FPS, _font
from .sun_diagnostics import END, START, analyze

B_ROOT = Path("output/sun_v3")
LABELS = ("V3-B  /  Stable adaptive", "V3-C  /  Quiet background",
          "V3-D  /  Golden silhouette", "Original  /  Bad Apple!!")
POSITIONS = ((304, 48), (976, 48), (304, 576), (976, 576))
BACKGROUND = "#141217"
INK = "#d6c9b9"
WIDTH, HEIGHT = SIZE
X, Y = ORIGIN
CROP_BOX = (X, Y, X + WIDTH, Y + HEIGHT)
CROP = f"crop={WIDTH}:{HEIGHT}:{X}:{Y}:exact=1"


def _encode(path, inputs, filters, audio_input):
    subprocess.run([
        "ffmpeg", "-v", "error", "-xerror", "-nostdin",
        *[arg for source in inputs for arg in ("-i", str(source))],
        "-filter_complex_threads", "1", "-filter_complex", filters,
        "-map", "[picture]", "-map", f"{audio_input}:a:0", "-c:a", "copy",
        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
        "-t", str((END - START) / FPS), "-movflags", "+faststart", str(path),
    ], check=True)


def _comparison(video, paths, staging):
    labels = Image.new("RGBA", (1920, 1080))
    draw = ImageDraw.Draw(labels)
    font = _font(20, True)
    for (x, y), label in zip(POSITIONS, LABELS):
        draw.text((x, y - 30), label, font=font, fill=INK, anchor="lt")
    header = staging / "labels.png"
    labels.save(header)

    # The original is indexed by decoded frame number, not by a time seek.
    # Reset every panel to the same 30 fps clock before stacking.
    clock = f"settb=1/{FPS},setpts=N"
    scale = "scale=640:480:flags=lanczos"
    filters = [
        f"[{i}:v]{CROP},{clock},{scale},setsar=1[p{i}]" for i in range(3)
    ]
    filters.extend([
        f"[3:v]trim=start_frame={START}:end_frame={END},{clock},"
        f"{scale}:force_original_aspect_ratio=decrease:reset_sar=1,"
        "pad=640:480:(ow-iw)/2:(oh-ih)/2,format=yuv420p[p3]",
        "[p0][p1][p2][p3]xstack=inputs=4:shortest=1:"
        f"layout={'|'.join(f'{x}_{y}' for x, y in POSITIONS)}:fill={BACKGROUND},"
        f"pad=1920:1080:0:0:color={BACKGROUND}[wall]",
        "[wall][4:v]overlay=format=yuv420[picture]",
    ])
    path = staging / "comparison_bcd.mp4"
    _encode(path, (*paths, video, header), ";".join(filters), audio_input=1)
    frames = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=nb_frames", "-of", "default=nw=1:nk=1", str(path),
    ], text=True).strip()
    if frames != str(END - START):
        raise ValueError(f"Expected {END - START} comparison frames, got {frames}")


def _still(folders, path):
    gap, header = 16, 56
    canvas = Image.new("RGB", (3 * WIDTH + 4 * gap, HEIGHT + header + gap), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    font = _font(24, True)
    for i, (folder, label) in enumerate(zip(folders, LABELS)):
        left = gap + i * (WIDTH + gap)
        source = folder / "frame_00944.png"
        with Image.open(source) as image:
            if image.width < X + WIDTH or image.height < Y + HEIGHT:
                raise ValueError(f"{source}: image does not contain the mosaic panel")
            canvas.paste(image.crop(CROP_BOX), (left, header))
        draw.text((left, 18), label, font=font, fill=INK, anchor="lt")
    canvas.save(path)


def compare(video: Path, out: Path) -> None:
    """Export B/C/D comparisons and cropped C/D clips into ``out``.

    The B input is relative to the current directory; C and D are in ``out``.
    Each video input must cover source frames 900–1049 (except the full original).
    C supplies the comparison audio; each standalone keeps its own audio.
    """
    if out.resolve() == B_ROOT.resolve() or any(
        (out / name).exists() for name in ("metrics.json", "metrics_frames.jsonl")
    ):
        raise ValueError("Use a separate output directory from the V2/A/B diagnostics")
    suffix = f"_{START}_{END}.mp4"
    modes = {
        "b": (B_ROOT / f"stable_adaptive{suffix}", B_ROOT / "stable_adaptive"),
        "c": (out / f"v3_c_quiet_background{suffix}", out / "c"),
        "d": (out / f"v3_d_golden_silhouette{suffix}", out / "d"),
    }
    paths, folders = zip(*modes.values())
    names = ("comparison_bcd.mp4", "comparison_bcd.png", "motion_sources.mp4",
             "v3_c_main.mp4", "v3_d_main.mp4", "metrics.json", "metrics_frames.jsonl")
    with TemporaryDirectory(dir=out) as temporary:
        staging = Path(temporary)
        _still(folders, staging / "comparison_bcd.png")
        _comparison(video, paths, staging)
        analyze(staging, modes=modes, labels=LABELS[:3])
        for key in ("c", "d"):
            _encode(staging / f"v3_{key}_main.mp4", [modes[key][0]],
                    f"[0:v]{CROP},setsar=1[picture]", audio_input=0)
        for name in names:
            (staging / name).replace(out / name)
