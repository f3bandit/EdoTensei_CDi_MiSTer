"""

Sync-card checks using rendered fields and captured stereo PCM

The images is generated from
https://github.com/Slamy/CDi_FMVTest/tree/main/audio_video_sync

A movie is played which provides visual flashes and audible beeps
that should match on playback.

"""

from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageStat

IMAGE_SHA256 = "834cdd72e213b59b3d568c1c95d2e5db3d5c937b64dec9f817eb68405a37413b"

# green.m1v and green.mp2, mastered by pink.psc.
# Decoding the first 180 pictures and six seconds of MP2 independently gives:
# center flashes at pictures 0,60,120; L at 0,60,90,120; R at 0,30,60,120,150.
# At the clip's 30 pictures/s, the corresponding MP2 bursts exceed |2000|
# 44.286 ms later (44.308 ms for some bursts). This is an encoded-media
# reference, not a measured real-player latency contract.
SOURCE_DELAY_MS = 44.3
MAX_ERROR_MS = 25.0  # One PAL field plus 5 ms for threshold/raster uncertainty.
MAX_DRIFT_MS = 25.0
CUES = {"center": (175, 118), "left": (65, 200), "right": (277, 200)}


def check_desync(text):
    """Supplement output checks with the internal DCLK/DTS diagnostic."""
    readings = []
    for line_number, line in enumerate(text.splitlines(), 1):
        fields = line.split()
        if not fields or fields[0] != "desync_valid":
            continue
        try:
            value = int(fields[3])
        except (IndexError, ValueError) as error:
            raise AssertionError(
                f"Sync card: malformed desync_valid at line {line_number}: {line}"
            ) from error
        # Match the steady-playback scale used by the existing sync checks.
        # One unit is 64 / 45000 seconds; 10 units are approximately 14.2 ms.
        assert (
            abs(value) <= 10
        ), f"Sync card: desync_valid {value} outside [-10, 10] at line {line_number}"
        readings.append(value)
    assert (
        len(readings) >= 30
    ), f"Sync card: only {len(readings)} desync_valid measurements; need at least 30"
    print(
        f"Sync card internal sync: {len(readings)} desync_valid measurements, "
        f"range [{min(readings)}, {max(readings)}]"
    )


def verify_image(path):
    if sha256(Path(path).read_bytes()).hexdigest() != IMAGE_SHA256:
        raise ValueError(
            f"Sync-card image differs from the shared Nobelia artifact: {path}"
        )


def tone_starts(samples):
    """Group the threshold crossings of a tone into one burst onset."""
    active = np.flatnonzero(np.abs(samples.astype(np.int32)) > 2000)
    if not len(active):
        return active
    return active[np.r_[True, np.diff(active) > 4410]]


def check(machine):
    text = machine.stdout_path.read_text(errors="replace")
    check_desync(text)
    start = re.findall(r"^AV start ticks=(\d+) samples=0$", text, re.M)
    rows = re.findall(r"^AV field=(\d+) ticks=(\d+) samples=(\d+)$", text, re.M)
    assert (
        len(start) == 1 and rows
    ), "Sync card: missing common audio/video timeline; select VMPEG audio"
    rows = [tuple(map(int, row)) for row in rows]
    frames, ticks, counts = np.asarray(rows, dtype=np.int64).T
    assert np.all(np.diff(frames) == 1), "Sync card: missing field timestamps"
    assert np.all(np.diff(ticks) > 0) and np.all(
        np.diff(counts) > 0
    ), "Sync card: invalid capture timeline"
    sample_ticks = np.r_[int(start[0]), ticks]
    sample_counts = np.r_[0, counts]

    def audio_time(indices):
        return np.interp(indices, sample_counts, sample_ticks) / 30_000_000

    flashes = {name: [] for name in CUES}
    previous = dict.fromkeys(CUES, False)
    initial_flash = dict.fromkeys(CUES, False)
    card_times = []

    def brightness(image, point):
        x, y = point
        # 384x256 movie, centered vertically in the application's 384x280
        # display. SIL expands each movie pixel to 4x4 capture pixels.
        box = (
            316 + 4 * (x - 1),
            152 + 4 * (y - 1),
            316 + 4 * (x + 2),
            152 + 4 * (y + 2),
        )
        return sum(ImageStat.Stat(image.crop(box)).mean[:3]) / 3

    previous_count = 0
    for frame, tick, count in rows:
        assert frame in machine.images, f"Sync card: missing rendered field {frame}"
        with Image.open(machine.images[frame]) as image:
            assert image.size == (
                1920,
                1248,
            ), f"Sync card: unexpected capture size {image.size}"
            # Reject boot screens using the card's gray background and black
            # horizontal scale; these points stay unchanged during flashes.
            card = (
                100 < brightness(image, (40, 100)) < 150
                and brightness(image, (100, 128)) < 80
            )
            if card:
                # A field contains a raster scan, not an instantaneous image.
                # Its midpoint bounds the flash onset to approximately one field.
                field_time = float(audio_time((previous_count + count) / 2))
                first_card = not card_times
                card_times.append(field_time)
                for name, point in CUES.items():
                    active = brightness(image, point) > 180
                    if first_card:
                        initial_flash[name] = active
                    if active and not previous[name]:
                        flashes[name].append(field_time)
                    previous[name] = active
            else:
                previous = dict.fromkeys(CUES, False)
        previous_count = count

    assert card_times, "Sync card: test picture never appeared"
    # Leave room for the delayed tone and don't treat a cut-off burst as missing.
    cutoff = card_times[-1] - 0.15
    flashes = {
        name: np.asarray([t for t in values if t <= cutoff])
        for name, values in flashes.items()
    }
    assert len(flashes["center"]) >= 2, "Sync card: need at least two center flashes"
    assert np.all(
        np.abs(np.diff(flashes["center"]) - 2) <= 0.04
    ), "Sync card: incorrect center flash cadence"
    for name in ("left", "right"):
        assert len(flashes[name]) >= 3, f"Sync card: need at least three {name} flashes"
    assert any(
        np.min(np.abs(flashes["left"] - t)) > 0.1 for t in flashes["right"]
    ), "Sync card: missing right-only cue"
    assert any(
        np.min(np.abs(flashes["right"] - t)) > 0.1 for t in flashes["left"]
    ), "Sync card: missing left-only cue"

    for channel in ("left", "right"):
        path = machine.output_dir / f"audio_{channel}.bin"
        assert path.stat().st_size % 2 == 0, f"Sync card: truncated {channel} PCM"
        pcm = np.fromfile(path, dtype="<i2")
        assert (
            counts[-1] <= len(pcm) <= counts[-1] + 1
        ), f"Sync card: incomplete {channel} PCM"
        tones = audio_time(tone_starts(pcm))
        # Only check complete events within the visible card observation window.
        tones = tones[(tones >= card_times[0] - 0.1) & (tones <= cutoff + 0.1)]
        visual = flashes[channel]
        assert len(tones) == len(
            visual
        ), f"Sync card: {channel} has {len(visual)} flashes but {len(tones)} tone bursts"
        delta = (tones - visual) * 1000
        if initial_flash[channel]:
            # The movie first appears with this cue already white: there was
            # no preceding dark card field, so its flash transition wasn't
            # observed. Keep its event/count check and report startup separately.
            print(
                f"Sync card {channel}: initial visible flash-to-tone delay {delta[0]:.1f} ms (startup)"
            )
            delta = delta[1:]
        assert (
            len(delta) >= 2
        ), f"Sync card: need two fully observed {channel} flash transitions"
        assert np.all(np.abs(delta - SOURCE_DELAY_MS) <= MAX_ERROR_MS), (
            f"Sync card: {channel} flash-to-tone delays {delta.round(1).tolist()} ms; "
            f"expected {SOURCE_DELAY_MS} +/- {MAX_ERROR_MS} ms"
        )
        assert (
            np.ptp(delta) <= MAX_DRIFT_MS
        ), f"Sync card: {channel} alignment drifts by {np.ptp(delta):.1f} ms"
        for t in flashes["center"]:
            assert (
                np.min(np.abs(visual - t)) <= 0.04
            ), f"Sync card: center flash has no {channel} corner cue"
        print(
            f"Sync card {channel}: {len(delta)} fully observed pairs; delays {delta.round(1).tolist()} ms"
        )
    print(
        f"Audio/video sync card passed: {len(flashes['center'])} center flashes, stereo cues, <= {MAX_ERROR_MS:g} ms error from encoded media"
    )
