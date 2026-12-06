#!/usr/bin/env python3
"""
Read delivered CD-i FMV application events from serial output.

"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


def _one(pattern, text):
    found = re.findall(pattern, text, re.MULTILINE)
    if len(found) != 1:
        raise ValueError("missing or duplicate serial record: " + pattern[:55])
    return found[0]


def parse_log(text, *, require_test_end=False):
    text = text.replace("\r\n", "\n")
    if "ERROR" in text or "FAIL:" in text:
        raise ValueError("application reported a failure")
    identity, speed, path = _one(
        r"^UCPROBE CONFIG id=(uncover-picture-mode-v[1234]) speed=(00000000|7fffffff) path=(/cd/STILLS/t01|host:t01) blanks=120$",
        text,
    )
    speed = "normal" if speed == "00000000" else "single"
    transport = "host" if path.startswith("host:") else "cd"
    current = identity.endswith("v4")
    pattern = r"^UCPROBE BEGIN count=(\d+) overflow=(\d+) blanks=(\d+) pics=(\d+)"
    pattern += r" start=([0-9a-f]{8}) end=([0-9a-f]{8})$" if current else "$"
    header = _one(pattern, text)
    count, overflow, blanks, pics = map(int, header[:4])
    if overflow or not 0 < count <= 256 or blanks != 120:
        raise ValueError("application capture overflowing or incomplete")
    _one(r"^UCPROBE END$", text)
    if current or require_test_end:
        _one(r"^FMVTEST END$", text)
    events = []
    keys = (
        "clock signal image picture pinf pics blank"
        if current
        else "clock signal image picture saved state pinf pics blank"
    ).split()
    for line in text.splitlines():
        if not line.startswith("UC "):
            continue
        parts = line.split()
        if len(parts) != len(keys) + 2 or int(parts[1]) != len(events):
            raise ValueError("invalid application event order or length")
        row = {
            key: int(value, 10 if key in ("pics", "blank") else 16)
            for key, value in zip(keys, parts[2:])
        }
        # Old reference projections contain two driver-private columns. They
        # are ignored; current applications neither read nor report them.
        row.pop("saved", None)
        row.pop("state", None)
        events.append(row)
    if (
        len(events) != count
        or events[-1]["blank"] != 120
        or events[-1]["pics"] != pics
        or events[-1]["signal"] != 0
    ):
        raise ValueError("missing final application sample")
    start, end = (
        map(lambda x: int(x, 16), header[4:])
        if current
        else (events[0]["clock"], events[-1]["clock"])
    )
    duration = ((end - start) & 0xFFFFFFFF) / 45000
    if not 1.8 < duration < 4:
        raise ValueError("invalid application capture duration")
    previous = 0
    previous_blank = 0
    picture_count = 0
    for row in events:
        row["seconds"] = ((row["clock"] - start) & 0xFFFFFFFF) / 45000
        if (
            not previous <= row["seconds"] <= duration
            or not previous_blank <= row["blank"] <= 120
        ):
            raise ValueError("application events out of order or outside capture")
        previous = row["seconds"]
        previous_blank = row["blank"]
        if row["signal"] & 0xF000 == 0xB000 and row["signal"] & 2:
            picture_count += 1
        if row["pics"] != picture_count:
            raise ValueError("inconsistent delivered picture count")
    signals = [row for row in events if row["signal"] & 0xF000 == 0xB000]
    buf = [row for row in signals if row["signal"] & 0x100]
    pictures = [row for row in signals if row["signal"] & 2]
    last = events[-1]
    obs = dict(
        first_buf_picture=buf[0]["picture"] if buf else None,
        first_buf_pinf=buf[0]["pinf"] if buf else None,
        delivered_buf_precedes_pic=(
            (bool(buf) and buf[0]["seconds"] < pictures[0]["seconds"])
            if pictures
            else None
        ),
        eos_signals=sum(bool(e["signal"] & 0x80) for e in signals),
        eoi_signals=sum(bool(e["signal"] & 0x40) for e in signals),
        nis_signals=sum(bool(e["signal"] & 0x200) for e in signals),
        pic_count=pics,
        pic_signals=len(pictures),
        buf_signals=len(buf),
        lpd_signals=sum(bool(e["signal"] & 0x10) for e in signals),
        image=last["image"],
        picture=last["picture"],
    )
    return dict(
        id=identity,
        speed=speed,
        transport=transport,
        complete=True,
        blanks=120,
        duration_seconds=duration,
        events=events,
        observations=obs,
        serial_sha256=sha256(text.encode()).hexdigest(),
        evidence="delivered application signals and readable video registers",
    )


def compare_capture(capture, expected):
    if capture["transport"] != "cd":
        raise ValueError("host-fed behavior needs its own real-hardware baseline")
    unsupported = set(expected) - set(capture["observations"])
    if unsupported:
        raise ValueError(
            "unavailable application observations: " + ", ".join(sorted(unsupported))
        )
    return [
        dict(
            observation=k,
            expected=v,
            actual=capture["observations"][k],
            passed=capture["observations"][k] == v,
        )
        for k, v in expected.items()
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    try:
        data = parse_log(a.log.read_text(errors="replace"))
        checks = []
        if a.reference:
            ref = parse_log(a.reference.read_text(errors="replace"))
            if ref["speed"] != data["speed"]:
                raise ValueError("reference speed differs")
            checks = compare_capture(data, ref["observations"])
        result = dict(
            capture=data,
            checks=checks,
            hardware_match=all(c["passed"] for c in checks) if checks else None,
            visual_check="manual video confirmation required",
        )
    except (ValueError, OSError) as error:
        p.error(str(error))
    names = (
        (1, "DER"),
        (2, "PIC"),
        (4, "GOP"),
        (8, "SOS"),
        (16, "LPD"),
        (32, "CNP"),
        (64, "EOI"),
        (128, "EOS"),
        (256, "BUF"),
        (512, "NIS"),
    )
    print("Delivered MPEG signals:")
    for event in data["events"]:
        if event["signal"] & 0xF000 == 0xB000:
            labels = "|".join(name for bit, name in names if event["signal"] & bit)
            print(
                f"  {event['seconds']:.6f}s {labels}: IMGSZ={event['image']:08x} PICSZ={event['picture']:08x}"
            )
    for key, value in data["observations"].items():
        print(f"{key}: {value}")
    if checks:
        print(
            f"Serial comparisons: {sum(c['passed'] for c in checks)}/{len(checks)} passed; video confirmation is separate."
        )
    for c in checks:
        if not c["passed"]:
            print(
                f"FAIL {c['observation']}: hardware={c['expected']} observed={c['actual']}"
            )
    if not checks:
        print("Measurement only: no hardware-baseline pass is claimed.")
    if a.output:
        a.output.write_text(json.dumps(result, indent=2) + "\n")
    return int(any(not c["passed"] for c in checks))


if __name__ == "__main__":
    raise SystemExit(main())
