"""The reviewed V6-B footage. No stock-library crawler or automatic downloads."""

import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .render import FPS

START, COUNT = 900, 150
RATE = 24000 / 1001  # All reviewed downloads are CFR, first video PTS 0.
DIV = 4  # Proxy coordinates; final rendering uses original pixels.

# Mixkit contributor handles and item pages. Keep the original 11 IDs in order.
SOURCES = [
    ("marcolopez", "waves-crash-on-the-shore-1078", "375f82d21f490c10e06be9a1810d237ffb9f488ba35836e32b3399748ee5f723"),
    ("marcolopez", "waves-crash-on-the-rocks-1081", "904d8653d53fca3866d0e05f112aa6e35c8b9d2da6d3dc0a3824313c3c3bde23"),
    ("rubenvelasco", "turquoise-ocean-background-with-foaming-waves-2091", "35e4fdafec85ca5edb5b9805ab3d0675b7e9c2df64104ed23ec1bbc6defd0c25"),
    ("mixkit", "sea-water-texture-waving-44372", "45225441ca5a4a87efd2f02e7d568928a2dff72928ed2f3eea88340b62ad3a8b"),
    ("marcolopez", "waves-crash-on-a-shore-with-boulders-1088", "788f30875f044393ae9ddaa8dace1715d067bb9d9845cda8ef4261c0844c77e6"),
    ("edgarfernandez", "sea-waves-hitting-the-sandy-seashore-1953", "44f4a69015341d47f27e54517bb243ebe83ab14923e32152ebe60a4673fedc43"),
    ("marcolopez", "sea-waves-in-a-little-bay-1954", "0985d0034985969755d3f74a5ad8666b295d66fd9427b50de8465512e73fa1f3"),
    ("mixkit", "foaming-waves-on-the-shore-of-a-beach-51505", "cf93a2d40151e2a37e7e0c33cf844bfb056f8c8e78026d789c6362f6356c961e"),
    ("marcolopez", "rock-formations-in-the-sea-in-a-view-from-above-44397", "3a6207cb5c1186389bbb3cb96c159fb5eda69b1ed3d4af72129cb8922740c04e"),
    ("mixkit", "overhead-view-of-a-rocky-coast-and-waves-crashing-51502", "9f17b98dda3363dc37032758c543a3e846f1cc908148ec934a49ff86af4e62a6"),
    ("mixkit", "aerial-view-of-sea-waves-crash-at-a-rock-51506", "6fbe5475bb5aac27bc5d354a8d962b1102dd86c5da36ee9ebce5237fd4c80987"),
    ("marcolopez", "waves-crash-on-a-cliff-1084", "c8751642fc11525fb95dd2c9df3d8f37fc94ae0c6276300bf97d0cf35f4eab7e"),
    ("marcolopez", "top-aerial-shot-of-seashore-with-rocks-1090", "4deb18bc7c06d4d1a2404d946dd4d7b14c7793b682dcaa84350b901231739f04"),
    ("edgarfernandez", "waves-reaching-the-shore-1925", "96a82a7753f0d91e67740ed8e4f0fd86ff993ad84440f4608114b44ac46ad232"),
    ("marcolopez", "sea-waves-hitting-seashore-rocks-1942", "0b2693a9bd1f628a26880f3837a4463b59495a815081261a6345848ead45e936"),
    ("marcolopez", "cliffs-in-the-sea-aerial-shot-1952", "495155d95c3eb749af60b504cde67d4d6689f00fb2cb29c79699bdbcb556d365"),
    ("matthiasgroeneveld", "sea-cliff-and-waves-3520", "4325e3836eb6ff1ccdd46175a9e31c2f562af83d2cee9a5dba43d6a207e1517a"),
    ("mixkit", "aerial-shot-of-a-small-rocky-island-44391", "3ef49fe732b1d3699c4d65d16ca4e61bc80c36942c7f4a88f76c543a0dd93a5d"),
    ("marcolopez", "rock-formation-of-an-archipelago-shot-from-above-44398", "4dd37dc3996f5e8b2b65ec47238a289ffbf17dffbcb08552800c6c0a4999d3f3"),
    ("rubenvelasco", "waves-of-the-sea-arriving-at-a-beach-44482", "081168997b0a5052253dffab19b6b183ae4310ab0c1069dde4a029d245cd4657"),
    ("rubenvelasco", "foamy-waves-on-the-shore-of-a-beach-44506", "8422927fdaab0624d80172b912545ff4b50dc3092d742af71c8d64bfec0766cd"),
    ("rubenvelasco", "texture-of-the-waves-covering-the-sand-of-a-beach-44507", "9289a11c5337989bb0174f72858f5dc5fd9b1abbf1037e4e9992cd6e97e2d8f3"),
    ("rubenvelasco", "texture-of-crystal-clear-and-calm-water-of-a-beach-50146", "83c8a40531bf1f80207b40226928a497989e995bbe495115c4bbfc10939a81d2"),
    ("rubenvelasco", "crystal-clear-turquoise-sea-water-in-an-aerial-view-50233", "1782168646233778332e1f4380e5b9c4ff96963af6b23d8210ffc2eb2106fffb"),
    ("rubenvelasco", "crystal-clear-water-flowing-on-a-rocky-shoreline-50250", "594fef0bf844ba52f65f7b1d82861daeec9c7990f05bd468f7ae790c74df5b80"),
    ("rubenvelasco", "aerial-view-of-crystal-clear-water-of-a-sunny-beach-50260", "0489893a71f0edd50117e7ed169bace6be5b2b9159ebfe78af94ae40b15ed2de"),
    ("mixkit", "small-peninsula-made-of-rocks-in-an-aerial-shot-51436", "51737384b3906d526cf4838319f0cf225067fc8477b7116604f0b8dbb55a49be"),
    ("mixkit", "aerial-view-of-waves-hitting-a-small-cliff-51455", "7f93363caf03d112a048dfe97a665b21445d20e4d637bfe6e5c8bb3a01e10237"),
    ("mixkit", "a-seashore-full-of-little-rocks-and-the-ocean-waves-51496", "7bb49ae5e8f67f0c5c89184f842a176a5e16814092edb41fe24d1ddf7f115bc1"),
    ("mixkit", "waves-breaking-on-the-shore-of-a-beach-51504", "bbae3b7370aca91a6eccca95644943fcc040569867e4b564d7126f048e321918"),
]

# Keep the horizon out of the search region in oblique views. Offsets are
# in native coordinates and apply throughout the entire take, not per frame.
TOP = {"51496": 384, "44506": 384, "44391": 384, "50250": 512}
WALL = ("1952", "1090", "1942", "1084", "44398", "51504", "44507", "3520",
        "51455", "50233", "51436", "50260", "1078", "1081", "2091", "44372")


def audit(data: Path, output: Path) -> list[dict]:
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for handle, slug, digest in SOURCES:
        key = slug.split("-")[-1]
        path = data / f"{key}.mp4"
        record = dict(id=key, author=f"@{handle}", page=f"https://mixkit.co/free-stock-video/{slug}/",
                      file=path.name, sha256=digest, top=TOP.get(key, 0))
        if path.is_file():
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(f"{path}: not the reviewed Full HD file; check {record['page']}")
            cap = cv2.VideoCapture(str(path))
            record.update(bytes=path.stat().st_size, frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                          width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            cap.release()
        records.append(record)
    manifest = dict(provider="Mixkit", license="Mixkit Stock Video Free License",
                    license_url="https://mixkit.co/license/modal/videoFree/",
                    terms="https://mixkit.co/terms/", attribution="Not required; credit Mixkit appreciated.",
                    fps="24000/1001", wall_ids=WALL, sources=records)
    (output / "sources.json").write_text(json.dumps(manifest, indent=2))
    if any("frames" not in r for r in records):
        raise FileNotFoundError(f"Save Mixkit Full HD downloads as {data}/<id>.mp4; see {output}/sources.json")
    return records


def wall(data: Path, output: Path, records: list[dict]) -> None:
    command = ["ffmpeg", "-v", "error", "-y"]
    filters = []
    by_id = {row["id"]: row for row in records}
    for i, key in enumerate(WALL):
        row = by_id[key]
        command.extend(["-threads", "2", "-ss", "3", "-i", str(data / row["file"])])
        filters.append(f"[{i}:v]fps={FPS},scale=480:270:force_original_aspect_ratio=increase,"
                       f"crop=480:270,setsar=1[v{i}]")
    filters.append("".join(f"[v{i}]" for i in range(16)) + "xstack=inputs=16:grid=4x4")
    subprocess.run(command + ["-filter_complex", ";".join(filters), "-frames:v", str(COUNT),
                               "-an", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                               str(output / "wall.mp4")], check=True)


def read_video(path: Path):
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            yield image
    finally:
        cap.release()


def proxies(data: Path, records: list[dict]):
    """One gray quarter-scale stream and a smaller colour thumbnail per native frame."""
    gray, colour = [], []
    for row in records:
        shape = (row["frames"], row["height"] // DIV, row["width"] // DIV)
        frames = np.empty(shape, np.uint8)
        rgb = np.empty((shape[0], shape[1] // 3, shape[2] // 3, 3), np.uint8)
        count = 0
        for image in read_video(data / row["file"]):
            small = cv2.resize(image, shape[:0:-1], interpolation=cv2.INTER_AREA)
            frames[count] = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            rgb[count] = cv2.resize(small, rgb.shape[2:0:-1], interpolation=cv2.INTER_AREA)[:, :, ::-1]
            count += 1
        if count != shape[0]:
            raise ValueError(f"Truncated video: {row['file']}")
        gray.append(frames)
        colour.append(rgb)
    return gray, colour
