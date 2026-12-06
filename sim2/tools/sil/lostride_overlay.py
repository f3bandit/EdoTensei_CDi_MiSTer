"""Fixture-backed lifetime and removal checks for Lost Ride's first mattes.

The first wide part has 125 pictures. Its data table starts at picture58 and
has67 entries (last124); ScanLine clears at125. Steer's two-field handoff
makes the cleared list visible by the next part. Anchor to the measured first
wide picture, never a fixed capture number or a failed arrow score.
"""
from hashlib import sha256
import re
import struct

import numpy as np
from PIL import Image

from .cadence import read_records
from .hardware_transition import correlation, logical_image

APP_HASH = "bd64b07700f898dceafeb77cc58a8e0a129d54ca1e737143e517b396910689d8"
PART_PICTURES = 125


def cpu_memory(path):
    raw = path.read_bytes()
    if len(raw) != 0x100000:
        raise AssertionError(f"Lost Ride overlay: unsupported RAM size: {path}")
    swapped = bytearray(raw)
    swapped[::2], swapped[1::2] = raw[1::2], raw[::2]
    return bytes(swapped)


def fixture_table(machine):
    """Audit the actual module and table in the completed run's RAM dumps.

    Offsets are from this exact Microware module's ScanLine instructions,
    not the differently laid out ELF. Globals are located by their three
    initialized matte opcodes; their pointers address base video RAM.
    """
    dvc = cpu_memory(machine.output_dir / "dvc_ramdump.bin")
    matches = []
    for offset in range(0, len(dvc) - 88, 2):
        if dvc[offset:offset + 2] != b"J\xfc":
            continue
        size = struct.unpack_from(">I", dvc, offset + 4)[0]
        if 88 <= size <= len(dvc) - offset and sha256(dvc[offset:offset + size]).hexdigest() == APP_HASH:
            matches.append(offset)
    if len(matches) != 1:
        raise AssertionError("Lost Ride overlay: captured application does not match audited fixture")
    module = dvc[matches[0]:]
    # partrec_ma[33], actual module offset0x1d0b4: sector17140,377 sectors,
    # timestamp step450000, flags0xc4 (data/mattes),125 pictures.
    part = struct.unpack_from(">IHIIH", module, 0x1d0b4)
    if part != (17140, 377, 450000, 0xc4, PART_PICTURES):
        raise AssertionError("Lost Ride overlay: unexpected first-wide part record")
    marker = bytes.fromhex("d180fc00d290fc00d190fc00")
    module_end = matches[0] + struct.unpack_from(">I", dvc, matches[0] + 4)[0]
    globals_at = [m.start() for m in re.finditer(re.escape(marker), dvc)
                  if not matches[0] <= m.start() < module_end]
    # The module's initialized-data image also contains these bytes; it is
    # not the live globals. Reject ambiguity outside that audited module.
    if len(globals_at) != 1:
        raise AssertionError("Lost Ride overlay: ambiguous matte globals")
    data_base = globals_at[0] + 0x1728
    first_ptr = struct.unpack_from(">I", dvc, data_base - 0x145a)[0]
    count_ptr = struct.unpack_from(">I", dvc, data_base - 0x1456)[0]
    table_ptr = struct.unpack_from(">I", dvc, data_base - 0x444c)[0]
    video = cpu_memory(final_video_dump(machine))
    if not (8 <= table_ptr < len(video) and count_ptr == table_ptr - 4 and first_ptr == table_ptr - 2):
        raise AssertionError("Lost Ride overlay: inconsistent first/count/table pointers")
    first = struct.unpack_from(">H", video, first_ptr)[0]
    count = struct.unpack_from(">H", video, count_ptr)[0]
    header = video[table_ptr - 8:table_ptr]
    if header != bytes.fromhex("617370730043003a") or (first, count) != (58, 67):
        raise AssertionError("Lost Ride overlay: different matte table; review fixture coverage")
    return dict(application_sha256=APP_HASH, module_offset=matches[0],
                data_base=data_base, table_pointer=table_ptr, header=header.hex(),
                first=first, count=count, part_pictures=PART_PICTURES)


def phase_frames(scans, anchor_frame, part_pictures=PART_PICTURES, *, anchor_picture=None):
    """Return the next-part boundary from picture progress, not elapsed fields."""
    anchor = next((r for r in scans if r["capture_frame"] == anchor_frame and r.get("visible")), None)
    if anchor_picture is None and anchor is None:
        raise AssertionError("Lost Ride overlay: missing first-wide scan record")
    start_picture = anchor["picture"] if anchor_picture is None else anchor_picture
    # Clear is prepared on the part's last picture. The next picture belongs
    # to the next part; allow neither an indefinitely retained matte nor a
    # test endpoint chosen by observing a failing image.
    return {r["capture_frame"]: r["picture"] >= start_picture + part_pictures
            for r in scans if r["capture_frame"] >= anchor_frame}, start_picture


def missing_source_pixels(actual, expected):
    """Detect an opaque black matte hiding independently decoded scene pixels.

    BMP and scanout use different RGB quantization (observed <=19/channel in
    the matched no-matte patch). The 60/20 gap distinguishes opaque coverage
    without requiring their RGB bytes to be identical. Background registration
    is separate from the sign patch, so a matte cannot select its own source.
    """
    return int(((expected.max(axis=2) >= 60) & (actual.max(axis=2) <= 20)).sum())


def check_removal(machine, scans, frames):
    available = {}
    decoded = 0
    for line in machine.stderr_path.read_text().splitlines():
        match = re.search(r"FMV Writing .*fmv_(\d+)\.bmp", line)
        if match:
            decoded = int(match[1]) + 1
        match = re.search(r"Written .*video_(\d+)\.(?:png|bmp)", line)
        if match:
            available[int(match[1])] = decoded
    by_frame = {r["capture_frame"]: r for r in scans}
    cache = {}
    rows = []
    for frame in sorted(frames):
        r = by_frame[frame]
        actual = np.asarray(logical_image(machine.images[frame]))
        dx, dy, cx, cy = (r[k] for k in ("display_x", "display_y", "crop_x", "crop_y"))
        best = (-1, None, None)
        for number in range(max(0, available.get(frame, 0) - 12), available.get(frame, 0)):
            if number not in cache:
                with Image.open(machine.output_dir / f"fmv_{number:03d}.bmp") as image:
                    cache[number] = np.asarray(image.convert("RGB"))
            source = cache[number]
            if source.shape[:2] != (176, 576):
                continue
            x, y = 40 - dx + cx, 90 - dy + cy
            background = source[y:y + 40, x:x + 60]
            if background.shape != (40, 60, 3):
                continue
            score = correlation(actual[90:130, 40:100], background)
            if score > best[0]:
                best = (score, number, source)
        score, number, source = best
        if score <= .85:
            raise AssertionError(f"Lost Ride overlay: cannot register source at frame{frame}: {score:.3f}")
        x, y = 100 - dx + cx, 85 - dy + cy
        expected = source[y:y + 65, x:x + 250]
        if expected.shape != (65, 250, 3):
            raise AssertionError(f"Lost Ride overlay: sign region outside source at frame{frame}")
        missing = missing_source_pixels(actual[85:150, 100:350], expected)
        rows.append(dict(frame=frame, picture=r["picture"], source=number,
                         registration_score=round(score, 4), hidden_pixels=missing))
        if missing:
            raise AssertionError(f"Lost Ride overlay: {missing} scene pixels still covered after table end at frame{frame}")
    return rows


def scan_records(machine):
    with machine.stdout_path.open() as stream:
        return [r for r in read_records(stream) if r["kind"] == "scan"]


def final_video_dump(machine):
    # Machine directories retain dumps from previous jobs. Select the final
    # dump named by this process, never an arbitrary file or the newest mtime.
    names = re.findall(r"^Writing .*[/\\](video_ramdump_\d+\.bin)!$",
                       machine.stdout_path.read_text(), flags=re.M)
    if len(names) != 1:
        raise AssertionError("Lost Ride overlay: require one logged final video RAM dump")
    return machine.output_dir / names[0]
