"""
Helper function for Lost Ride frame analysis

Check the first wide-picture transition against the real-card observations.

Picture identities come from decoded BMP hashes. Cadence metadata locates the
rendered source patch even when stale geometry makes the displayed layout wrong.
The independent fixed-position patches then check the recorded hardware layout.
The second picture's right clip is an expected hardware transient, not an error.
"""

from hashlib import sha256
import json
import re

import numpy as np
from PIL import Image

from .cadence import read_records


def correlation(a, b):
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    b = np.asarray(b, dtype=np.float32).reshape(-1)
    a = a - a.mean()
    b = b - b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm else 0.0


def logical_image(path):
    from .analysis import find_test_canvas

    with Image.open(path) as image:
        if image.size != (1920, 1248):
            raise ValueError(f"unsupported Lost Ride capture geometry: {image.size}")
        canvas = find_test_canvas(image)
        if canvas is None or (canvas[2] - canvas[0], canvas[3] - canvas[1]) != (
            1536,
            1120,
        ):
            raise ValueError(
                f"missing or unsupported Lost Ride canvas in {path}: {canvas}"
            )
        return (
            image.convert("RGB")
            .crop(canvas)
            .resize((384, 280), Image.Resampling.NEAREST)
        )


def measure(video_dir, stdout_path, reference_path, frames=None, *, stderr_path=None):
    reference = json.loads(reference_path.read_text())
    expected = {p["identity"]: p for p in reference["pictures"]}
    sources = {}
    decoded_identities = {}
    for path in video_dir.glob("fmv_*.bmp"):
        identity = sha256(path.read_bytes()).hexdigest()
        decoded_identities[int(path.stem.split("_")[-1])] = identity
        if identity in expected:
            with Image.open(path) as image:
                if image.size != (576, 176):
                    raise ValueError(f"unexpected reference picture size: {path}")
                sources[identity] = image.convert("L").copy()

    # Temporal references restart at each GOP, and this stream leaves its
    # timecode at zero. Bind candidates to the decoder's recent output rather
    # than treating those metadata values as globally unique identities.
    # This is independent of the rendered pixels, so a blank/stale initial
    # picture still fails all the image checks below.
    available_at_capture = None
    if stderr_path is not None:
        available_at_capture = {}
        decoded = 0
        for line in stderr_path.read_text().splitlines():
            picture = re.search(r"FMV Writing .*fmv_(\d+)\.bmp", line)
            if picture:
                decoded = int(picture[1]) + 1
            capture = re.search(r"Written .*video_(\d+)\.(?:png|bmp)", line)
            if capture:
                available_at_capture[int(capture[1])] = {
                    decoded_identities.get(number)
                    for number in range(max(0, decoded - 12), decoded)
                }

    issues = []
    for identity in expected.keys() - sources.keys():
        issues.append(
            f"missing decoded reference picture {expected[identity]['source_label']}"
        )
    by_temporal = {p["temporal_reference"]: p for p in reference["pictures"]}
    rows = []
    with stdout_path.open() as stream:
        records = list(read_records(stream))
    if not any(record["kind"] == "scan" for record in records):
        return dict(
            valid=False,
            issues=[
                "missing FMV_CADENCE scan records; rebuild the simulator with "
                "the simulation-only cadence probe and rerun the capture"
            ],
            matched_pictures=0,
            matched_fields=0,
            records=[],
            reference=str(reference_path),
        )
    for record in records:
        frame = record["capture_frame"]
        if record["kind"] != "scan" or not record.get("visible"):
            continue
        if frames and not frames[0] <= frame <= frames[1]:
            continue
        temporal = record.get("player_status", 0) >> 2
        if record.get("player_timecode") != 0 or temporal not in by_temporal:
            continue
        has_shape = "player_width" in record and "player_height" in record
        if has_shape and (record["player_width"], record["player_height"]) != (
            576,
            176,
        ):
            continue
        target = by_temporal[temporal]
        if available_at_capture is not None:
            if frame not in available_at_capture:
                issues.append(f"missing decoder/capture association at capture {frame}")
                continue
            if target["identity"] not in available_at_capture[frame]:
                continue
        source = sources.get(target["identity"])
        if source is None:
            continue
        path = next(
            (
                video_dir / f"video_{frame:03d}{ext}"
                for ext in (".png", ".bmp")
                if (video_dir / f"video_{frame:03d}{ext}").exists()
            ),
            None,
        )
        if path is None:
            issues.append(f"missing capture {frame}")
            continue
        image = logical_image(path)
        gray = image.convert("L")
        dx, dy = record["display_x"], record["display_y"]
        cx, cy = record["crop_x"], record["crop_y"]
        identity_score = correlation(
            gray.crop((dx + 40, dy + 43, dx + 100, dy + 83)),
            source.crop((cx + 40, cy + 43, cx + 100, cy + 83)),
        )
        # Older logs have no picture dimensions. Use content to distinguish
        # the earlier narrow clip; new logs identify the wide format directly.
        if not has_shape and identity_score < 0.90:
            continue
        top_score = correlation(
            gray.crop((40, 90, 100, 130)), source.crop((136, 43, 196, 83))
        )
        bottom_score = correlation(
            gray.crop((40, 198, 90, 210)), source.crop((136, 151, 186, 163))
        )
        pixels = np.asarray(image)
        black_columns = np.all(pixels[90:170] == 0, axis=2).mean(axis=0) > 0.98
        edge = 375
        while edge > 0 and black_columns[edge - 1]:
            edge -= 1
        edge = edge if edge < 372 else None
        failures = []
        if identity_score < 0.85:
            failures.append("decoded picture/content mismatch")
        tolerance = reference["geometry_tolerance"]
        if (
            abs(cx - dx - reference["expected_net_crop_x"]) > tolerance
            or abs(dy - cy - reference["expected_net_display_y"]) > tolerance
        ):
            failures.append("stale or incorrect applied window geometry")
        if top_score < 0.85 or bottom_score < 0.85:
            failures.append(
                "background differs from the recorded layout (including lower image extent)"
            )
        wanted_edge = target["right_clip_edge"]
        if wanted_edge is None:
            if edge is not None:
                failures.append(f"unexpected right-hand clipping at {edge}")
        elif (
            edge is None or abs(edge - wanted_edge) > reference["right_edge_tolerance"]
        ):
            failures.append(
                f"recorded right-hand clip at {wanted_edge} is missing or displaced (got {edge})"
            )
        row = dict(
            frame=frame,
            picture=record["picture"],
            source=target["source_label"],
            identity=target["identity"],
            identity_score=round(identity_score, 4),
            top_score=round(top_score, 4),
            bottom_score=round(bottom_score, 4),
            right_clip_edge=edge,
            display=[dx, dy],
            crop=[cx, cy],
            failures=failures,
        )
        if "window_width" in record and "window_height" in record:
            row["window"] = [record["window_width"], record["window_height"]]
        rows.append(row)
        issues.extend(
            f"source {row['source']} at capture {frame}: {failure}"
            for failure in failures
        )
    observed = {r["identity"] for r in rows}
    for identity in expected.keys() - observed:
        issues.append(
            f"no displayed fields identified for source {expected[identity]['source_label']}"
        )
    return dict(
        valid=not issues,
        issues=issues,
        matched_pictures=len(observed),
        matched_fields=len(rows),
        records=rows,
        reference=str(reference_path),
    )


def checked_anchor(report, reference):
    """Use a complete, successful transition report across a gameplay checkpoint."""
    identities = {p["identity"] for p in reference["pictures"]}
    rows = report.get("records", [])
    if (
        not report.get("valid")
        or report.get("issues")
        or {r["identity"] for r in rows} != identities
        or any(r.get("failures") for r in rows)
    ):
        raise AssertionError(
            "Lost Ride transition context is not a complete passing hardware check"
        )
    first = reference["pictures"][0]["identity"]
    row = min((r for r in rows if r["identity"] == first), key=lambda r: r["frame"])
    if not isinstance(row.get("picture"), int):
        raise AssertionError(
            "Lost Ride transition context lacks picture counter; rerun parent transition analysis"
        )
    return row["frame"], row["picture"]
