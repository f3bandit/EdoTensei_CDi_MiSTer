"""Uncover contracts observed only through guest UART and rendered video."""

from hashlib import sha256
import json
import re
from pathlib import Path

from .fmv_serial import parse_log, compare_capture

# Application observations from the instrumented real-card normal-v2 and
# single-step-v1 recordings. An uninstrumented hardware repeat remains pending.
EXPECTED_COMMON = {
    "first_buf_picture": 0,
    "first_buf_pinf": 0,
    "eos_signals": 1,
    "eoi_signals": 1,
    "nis_signals": 1,
    "buf_signals": 1,
    "lpd_signals": 0,
    "image": 0x010800BC,
}
EXPECTED = {
    "normal": dict(
        EXPECTED_COMMON,
        delivered_buf_precedes_pic=None,
        pic_count=0,
        pic_signals=0,
        picture=0,
    ),
    "single": dict(
        EXPECTED_COMMON,
        delivered_buf_precedes_pic=True,
        pic_count=1,
        pic_signals=1,
        picture=0x010800BC,
    ),
}
IMAGE_SHA256 = {
    "normal": "9ddf130c97a977ad9c85b34306d45c7727468ffc374ca9869625598fa854ccef",
    "single": "af14ab56d565882dffec365794f3301eac9dd024c7728d2424cc124d6b95ab0e",
    "alltabs": "b9614645331fbd77cbfcd054d692f28d3d825eb896368627e91fea745c06973b",
}
# Pixel fingerprint of the known visible SIL output, not an analog hardware oracle.
VISIBLE_ROI = (316, 104, 1372, 856)
VISIBLE_SIZE = (1920, 1248)
VISIBLE_SHA256 = "01ce19b135d096e68adc93801dbc831f4e1840b56747e3e5cafc174c5844aacc"


def verify_image(speed, path):
    expected = IMAGE_SHA256[speed]
    if sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise ValueError(
            f"Uncover {speed}: image differs from the shared Nobelia artifact: {path}"
        )


def visible_picture(machine):
    from PIL import Image

    for _, path in sorted(machine.images.items(), reverse=True):
        with Image.open(path) as frame:
            if (
                frame.size == VISIBLE_SIZE
                and sha256(frame.convert("RGB").crop(VISIBLE_ROI).tobytes()).hexdigest()
                == VISIBLE_SHA256
            ):
                return True
    return False


def check_events(machine, *, speed):
    capture = parse_log(
        (machine.output_dir / "uartlog").read_text(errors="replace"),
        require_test_end=True,
    )
    if capture["speed"] != speed or capture["transport"] != "cd":
        raise ValueError("wrong Uncover playback speed or transport")
    checks = compare_capture(capture, EXPECTED[speed])
    if speed == "normal":
        visible = visible_picture(machine)
        checks.append(
            dict(
                observation="normal_picture_visible_without_pic",
                expected=True,
                actual=visible,
                passed=visible,
            )
        )
    report = dict(
        speed=speed,
        passed=all(c["passed"] for c in checks),
        checks=checks,
        capture=capture,
        evidence="guest serial output and rendered video only",
    )
    destination = machine.stdout_path.parent
    (destination / "uncover-events.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    failures = [
        f"{c['observation']}: hardware={c['expected']} observed={c['actual']}"
        for c in checks
        if not c["passed"]
    ]
    if failures:
        raise AssertionError(f"Uncover {speed}: " + "; ".join(failures))
    obs = capture["observations"]
    print(
        f"Uncover {speed} passed: {len(checks)} hardware comparisons; complete 120-blank serial capture, "
        f"PIC={obs['pic_count']}, BUF={obs['buf_signals']}, LPD={obs['lpd_signals']}; no RAM extraction"
    )


def check_alltabs(machine):
    """The real-card recording ends at four PICs after BUF/abort."""
    text = (
        (machine.output_dir / "uartlog")
        .read_text(errors="replace")
        .replace("\r\n", "\n")
    )
    if "FAIL:" in text or "ERROR" in text:
        raise AssertionError("Uncover alltabs: application reported an error")
    found = re.findall(
        r"^ALLTABS pics=(\d+) state=(\d+) rows=(\d+)$", text, re.MULTILINE
    )
    if len(found) != 1 or len(re.findall(r"^ALLTABS END$", text, re.MULTILINE)) != 1:
        raise AssertionError("Uncover alltabs: missing or duplicate completed capture")
    pictures, state, rows = map(int, found[0])
    # In the fourth MPEG picture these tab-interior pixels are blue; in the
    # unwanted fifth picture they are brown. Coordinates include PAL capture
    # origin (316,104) and 4x scaling of the 368x272 MPEG image.
    from PIL import Image

    tail = sorted(machine.images.items())[-8:]
    if len(tail) != 8:
        raise AssertionError("Uncover alltabs: insufficient final video coverage")
    for number, path in tail:
        with Image.open(path) as frame:
            pixels = frame.convert("RGB")
            for x in (156, 172, 188, 204):
                red, green, blue = pixels.getpixel((316 + 4 * x + 2, 104 + 4 * 220 + 2))
                if not (blue - red > 40 and blue - green > 40):
                    raise AssertionError(
                        f"Uncover alltabs: final tab is not closed in field {number}; sample x={x}: RGB={red},{green},{blue}"
                    )
    print(
        f"Uncover alltabs: final tab held closed; PIC={pictures} (hardware: 4), state={state}, samples={rows}"
    )
    if pictures != 4 or state != 2 or not 0 < rows <= 1000:
        raise AssertionError(
            f"Uncover alltabs: expected 4 PICs, completed BUF abort and samples; got PIC={pictures}, state={state}, rows={rows}"
        )
    print(
        f"Uncover alltabs passed: {pictures} PICs, BUF abort completed, {rows} recorded samples, final tab held closed"
    )
