"""Measure MPEG picture presentation, independently of image correctness.

The probe's field counter is authoritative. capture_frame is the next video
capture number inferred from the harness log, for locating the corresponding
images; it is not used to calculate hold durations. PIC observes the RTL's
presentation event, not the pixels delivered by an external HDMI scaler.
"""

from collections import Counter
import re


def read_records(lines):
    capture_frame = 0
    first_capture_seen = False
    pending = []
    previous_cycle = -1
    origin_revision = 0
    last_origin = None
    for line in lines:
        capture = re.search(r"Written video_(\d+)\.(?:png|bmp)", line)
        if capture:
            if not first_capture_seen:
                # A restored run can start at any frame. Its first scan occurs
                # before its first Written marker; bind that prelude to the
                # actual first capture instead of silently assigning frame0.
                for record in pending:
                    record["capture_frame"] = int(capture[1])
                    yield record
                pending.clear()
                first_capture_seen = True
            capture_frame = int(capture[1]) + 1
        if "I$SetStt" in line and "SetStt MV_Org" in line:
            words = line.split("I$SetStt", 1)[1].split()
            origin = int(words[3], 16)
            if origin != last_origin:
                origin_revision += 1
                last_origin = origin
        if "FMV_CADENCE " not in line:
            continue
        values = dict(
            part.split("=", 1) for part in line.split("FMV_CADENCE ", 1)[1].split()
        )
        kind = values.pop("kind")
        record = {key: int(value) for key, value in values.items()}
        record.update(kind=kind, capture_frame=capture_frame)
        if last_origin is not None:
            record["origin_revision"] = origin_revision
        if record["cycle"] < previous_cycle:
            raise ValueError(
                "cadence cycles went backwards; analyze each simulator run separately"
            )
        previous_cycle = record["cycle"]
        if first_capture_seen:
            yield record
        else:
            pending.append(record)
    yield from pending


def measure(records, frame_range=None, expected_hold=None):
    """Return observations; only enforce a hold duration when explicitly supplied.

    Intervals across reset, inactive playback, slow motion or sync-mode changes
    are excluded. A trailing hold is lower-bounded by the final field sample,
    so a freeze cannot disappear just because no next PIC occurs.
    """
    intervals = []
    tails = []
    underflows = []
    presentations = 0
    selections = 0
    samples = 0
    observations = []
    previous = None
    last_field = None
    mode = None

    def finish_segment():
        if previous is not None and last_field is not None:
            held = last_field["field"] - previous["field"]
            if held > 0:
                tails.append(dict(previous, fields_at_least=held))

    for record in records:
        if (
            frame_range
            and not frame_range[0] <= record["capture_frame"] <= frame_range[1]
        ):
            continue
        samples += 1
        observations.append(record)
        current_mode = (record["active"], record["sync"], record["slow"])
        if record["kind"] == "reset" or current_mode != mode:
            finish_segment()
            previous = None
            last_field = None
        mode = current_mode
        if record["kind"] == "reset" or not record["active"] or record["slow"]:
            continue
        if record["kind"] == "field":
            last_field = record
        elif record["kind"] == "select":
            selections += 1
        elif record["kind"] == "underflow":
            underflows.append(record)
        elif record["kind"] == "present":
            presentations += 1
            if previous is not None:
                interval = {
                    "start_frame": previous["capture_frame"],
                    "end_frame": record["capture_frame"],
                    "picture": previous["picture"],
                    "next_picture": record["picture"],
                    "fields": record["field"] - previous["field"],
                    "cycles": record["cycle"] - previous["cycle"],
                    "before": previous,
                    "after": record,
                }
                intervals.append(interval)
            previous = record
    finish_segment()
    if not samples:
        raise ValueError(
            "no FMV_CADENCE records in the requested range; rebuild with the cadence probe"
        )
    if not intervals:
        raise ValueError(
            "no consecutive normal-speed PIC events in the requested range"
        )
    histogram = Counter(item["fields"] for item in intervals)
    anomalies = (
        []
        if expected_hold is None
        else [item for item in intervals if item["fields"] != expected_hold]
    )
    long_tails = (
        []
        if expected_hold is None
        else [item for item in tails if item["fields_at_least"] > expected_hold]
    )
    return {
        "frame_range": frame_range,
        "presentations": presentations,
        "selections": selections,
        "hold_fields": dict(sorted(histogram.items())),
        "expected_hold": expected_hold,
        "intervals": intervals,
        "anomalies": anomalies,
        "trailing_holds": tails,
        "long_trailing_holds": long_tails,
        "underflows": underflows,
        "observations": observations,
        "scanout": measure_scanout(observations, expected_hold),
        "pan": measure_pan(observations),
    }


def measure_pan(records):
    """Observe horizontal window steps, independent of MPEG picture holds.

    A per-picture auto-pan fixture should advance once per selected picture
    after movement starts. Vertical changes and playback/mode transitions
    establish new segments; the initial stationary pose is not a pan step.
    This is a fixture contract, not a rule for arbitrary games or scroll mode.
    """
    intervals = []
    tails = []
    previous = last_update = last_scan = None
    mode = None

    def finish():
        if last_update is not None and last_scan is not None:
            tails.append(
                dict(
                    last_update,
                    pictures_at_least=last_scan["picture"] - last_update["picture"],
                )
            )

    for row in records:
        current_mode = (row["active"], row["sync"], row["slow"])
        if row["kind"] == "reset" or current_mode != mode:
            finish()
            previous = last_update = last_scan = None
        mode = current_mode
        if row["kind"] != "scan" or not row["active"] or row["slow"]:
            continue
        if not row["visible"]:
            finish()
            previous = last_update = last_scan = None
            continue
        vertical = lambda item: (item.get("display_y", 0), item.get("crop_y", 0))
        horizontal = lambda item: (item.get("display_x", 0), item.get("crop_x", 0))
        if previous is not None and vertical(row) != vertical(previous):
            finish()
            last_update = last_scan = None
        elif previous is not None and horizontal(row) != horizontal(previous):
            if last_update is not None:
                interval = {
                    "start_frame": last_update["capture_frame"],
                    "end_frame": row["capture_frame"],
                    "fields": row["field"] - last_update["field"],
                    "pictures": row["picture"] - last_update["picture"],
                    "before": last_update,
                    "after": row,
                }
                if "origin_revision" in last_update and "origin_revision" in row:
                    interval["origin_requests"] = (
                        row["origin_revision"] - last_update["origin_revision"]
                    )
                intervals.append(interval)
            last_update = row
        previous = last_scan = row
    finish()
    return {
        "intervals": intervals,
        "step_fields": dict(
            sorted(Counter(item["fields"] for item in intervals).items())
        ),
        "step_pictures": dict(
            sorted(Counter(item["pictures"] for item in intervals).items())
        ),
        "anomalies": [
            item
            for item in intervals
            if item["pictures"] == 0
            or (
                item["pictures"] > 1
                and item.get("origin_requests", item["pictures"]) >= item["pictures"]
            )
        ],
        "guest_pauses": [
            item
            for item in intervals
            if item["pictures"] > 1
            and item.get("origin_requests", item["pictures"]) < item["pictures"]
        ],
        "long_trailing_holds": [
            item for item in tails if item["pictures_at_least"] > 1
        ],
    }


def measure_scanout(records, expected_hold=None):
    """Measure changes of the buffer actually latched by frameplayer.

    The first visible span of each segment is left-censored: it may already
    have been on screen before the requested range. Start measuring on the
    first observed buffer change, and retain a lower bound on the final span.
    """
    intervals = []
    tails = []
    previous = None
    last = None
    anchored = False
    mode = None
    scans = 0

    def finish():
        if previous is not None and last is not None:
            tails.append(
                dict(
                    previous,
                    fields_at_least=last["field"] - previous["field"] + 1,
                    left_censored=not anchored,
                )
            )

    for row in records:
        current_mode = (row["active"], row["sync"], row["slow"])
        if row["kind"] == "reset" or current_mode != mode:
            finish()
            previous = last = None
            anchored = False
        mode = current_mode
        if row["kind"] != "scan" or not row["active"] or row["slow"]:
            continue
        if not row["visible"]:
            finish()
            previous = last = None
            anchored = False
            continue
        scans += 1
        if last is not None and row["field"] != last["field"] + 1:
            raise ValueError(
                "missing or duplicate scan field; cannot measure scanout cadence"
            )
        identity = lambda item: (
            item["player_y"],
            item["player_timecode"],
            item["player_status"],
        )
        if previous is None:
            previous = row
        elif identity(row) != identity(previous):
            if anchored:
                intervals.append(
                    {
                        "start_frame": previous["capture_frame"],
                        "end_frame": row["capture_frame"],
                        "fields": row["field"] - previous["field"],
                        "before": previous,
                        "after": row,
                    }
                )
            previous = row
            anchored = True
        last = row
    finish()
    return {
        "scans": scans,
        "hold_fields": dict(
            sorted(Counter(item["fields"] for item in intervals).items())
        ),
        "intervals": intervals,
        "anomalies": (
            []
            if expected_hold is None
            else [item for item in intervals if item["fields"] != expected_hold]
        ),
        "trailing_holds": tails,
        "long_trailing_holds": (
            []
            if expected_hold is None
            else [item for item in tails if item["fields_at_least"] > expected_hold]
        ),
    }


def describe(report):
    holds = ", ".join(
        f"{fields} fields: {count}" for fields, count in report["hold_fields"].items()
    )
    return (
        f"MPEG cadence: {report['presentations']} PIC events, "
        f"{report['selections']} selections; picture holds [{holds}]; "
        f"{len(report['underflows'])} underflow events; "
        f"scanout buffer holds {report['scanout']['hold_fields']} "
        f"across {report['scanout']['scans']} visible fields; "
        f"pan steps by picture {report['pan']['step_pictures']}"
    )
