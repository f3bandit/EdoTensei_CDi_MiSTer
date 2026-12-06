"""Register rendered pictures against the preserved original-card pan reference."""

from functools import lru_cache
from hashlib import sha256
import json
import re

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

from .hardware_transition import logical_image


def measure(video_dir, stderr_path, reference_path, frames=None):
    reference = json.loads(reference_path.read_text())
    expected = {}
    for row in reference["records"]:
        identity, crop = row["identity"], row["crop"]
        if identity in expected and expected[identity] != crop:
            raise ValueError(
                "hardware reference has conflicting crops for the same picture"
            )
        expected[identity] = crop

    @lru_cache(maxsize=24)
    def source_windows(number):
        path = video_dir / f"fmv_{number:03d}.bmp"
        if not path.exists():
            return None
        data = path.read_bytes()
        with Image.open(path) as image:
            if image.size != (576, 176):
                return None
            source = np.asarray(image.convert("L"), dtype=np.float32)
        windows = sliding_window_view(source[43:83], (40, 60))[0, :233]
        centered = windows - windows.mean(axis=(1, 2), keepdims=True)
        norms = np.sqrt((centered * centered).sum(axis=(1, 2)))
        return centered, norms, sha256(data).hexdigest()

    decoded = 0
    records = []
    unmatched = 0
    for line in stderr_path.read_text().splitlines():
        picture = re.search(r"FMV Writing .*fmv_(\d+)\.bmp", line)
        if picture:
            decoded = int(picture[1]) + 1
        capture = re.search(r"Written .*video_(\d+)\.(png|bmp)", line)
        if not capture:
            continue
        frame = int(capture[1])
        if frames and not frames[0] <= frame <= frames[1]:
            continue
        candidates = [
            (number, source_windows(number))
            for number in range(max(0, decoded - 12), decoded)
        ]
        # Boot/intro frames cannot contain any of the measured pan pictures.
        # Their canvas need not have the game's black padding used below.
        if not any(
            sample is not None and sample[2] in expected for _, sample in candidates
        ):
            unmatched += 1
            continue
        logical = logical_image(video_dir / f"video_{frame:03d}.{capture[2]}")
        target = np.asarray(logical.convert("L"), dtype=np.float32)[90:130, 40:100]
        target = target - target.mean()
        target_norm = np.sqrt((target * target).sum())
        best = (-1.0, None, None, None)
        for number, sample in candidates:
            if sample is None:
                continue
            windows, norms, identity = sample
            scores = np.einsum("ijk,jk->i", windows, target) / np.maximum(
                norms * target_norm, 1
            )
            x = int(scores.argmax())
            if scores[x] > best[0]:
                best = (float(scores[x]), number, x - 40, identity)
        score, number, crop, identity = best
        if score <= 0.85 or identity not in expected:
            unmatched += 1
            continue
        records.append(
            dict(
                frame=frame,
                source=number,
                identity=identity,
                crop=crop,
                expected=expected[identity],
                score=round(score, 4),
            )
        )
    return dict(
        reference_commit=reference["source_commit"],
        matched_fields=len(records),
        matched_pictures=len({r["identity"] for r in records}),
        reference_pictures=len(expected),
        unmatched_fields=unmatched,
        mismatches=[r for r in records if r["crop"] != r["expected"]],
        records=records,
    )
