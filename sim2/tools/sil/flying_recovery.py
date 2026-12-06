"""Measure Flying Mattes position recovery against the three player controls.

Compare poses and square-sized displacement steps without imposing cadence.
The user-approved interim acceptance requires sustained recovery during motion;
exact hardware trajectory/timing remains a separately reported diagnostic.
"""

import json

from PIL import Image

from .analysis import find_test_canvas

EXPECTED_WHITE = (100, 100, 116, 116)


def pose_runs(rows):
    runs = []
    for row in rows:
        frame, pose = row["frame"], row["pose"]
        if runs and runs[-1]["pose"] == pose and runs[-1]["last"] + 1 == frame:
            runs[-1]["last"] = frame
        else:
            runs.append(dict(first=frame, last=frame, pose=pose))
    return runs


def summarize(rows):
    runs = pose_runs(rows)
    pause = next(
        (r for i, r in enumerate(runs) if i >= 4 and r["last"] - r["first"] + 1 >= 10),
        None,
    )
    if pause is None:
        raise ValueError("Flying Mattes: no completed moving/held/moving sequence")
    resume = pause["last"] + 1
    if not any(r["frame"] == resume for r in rows):
        raise ValueError("Flying Mattes: missing first resumed pose")
    tail = runs[-1]
    final_hold = tail["first"] if tail["last"] - tail["first"] + 1 >= 10 else None
    post = [r for r in rows if r["frame"] >= resume]
    if [r["frame"] for r in post] != list(range(resume, post[-1]["frame"] + 1)):
        raise ValueError("Flying Mattes: gaps in post-resume observations")
    moving = [r for r in post if final_hold is None or r["frame"] < final_hold]
    bad = [r for r in moving if not r["centered"]]
    # A later isolated centered field is not recovery. Require the complete
    # remaining captured sequence to stay centered, and report moving support.
    last_bad = max((r["frame"] for r in post if not r["centered"]), default=resume - 1)
    recovery = last_bad + 1 if last_bad < post[-1]["frame"] else None
    before = [r for r in rows if r["frame"] < pause["first"]]
    return dict(
        pause=pause,
        first_resumed_field=resume,
        final_hold_start=final_hold,
        pre_pause_fields=len(before),
        pre_pause_displaced_fields=sum(not r["centered"] for r in before),
        moving_post_resume_fields=len(moving),
        displaced_moving_fields=len(bad),
        first_displaced_field=bad[0]["frame"] if bad else None,
        sustained_centering_start=recovery,
        centered_moving_fields_after_recovery=sum(
            r["centered"] and recovery is not None and r["frame"] >= recovery
            for r in moving
        ),
        final_white=post[-1]["white"],
        post_resume_pose_steps=[
            dict(
                frame=r["first"],
                pose=r["pose"],
                step=next(x["step"] for x in rows if x["frame"] == r["first"]),
            )
            for r in runs
            if r["first"] >= resume
        ],
        rows=rows,
    )


def measure(machine):
    rows = []
    for frame, path in sorted(machine.images.items()):
        with Image.open(path) as image:
            canvas = find_test_canvas(image)
            if canvas is None:
                if rows:
                    raise ValueError(f"Flying Mattes: missing canvas at frame{frame}")
                continue
            active = (
                image.crop(canvas)
                .resize((384, 280), Image.Resampling.NEAREST)
                .convert("L")
            )
        white = active.point(lambda value: 255 if value >= 200 else 0)
        bounds = white.getbbox()
        if bounds is None or (bounds[2] - bounds[0], bounds[3] - bounds[1]) != (16, 16):
            if rows:
                raise ValueError(
                    f"Flying Mattes: missing/invalid square at frame{frame}"
                )
            continue
        box = active.point(lambda value: 255 if value >= 50 else 0).getbbox()
        quadrant = (int(bounds[0] - box[0] > 8), int(bounds[1] - box[1] > 8))
        pose = {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}[quadrant]
        rows.append(
            dict(
                frame=frame,
                white=list(bounds),
                pose=pose,
                centered=all(abs(a - b) <= 1 for a, b in zip(bounds, EXPECTED_WHITE)),
                step=[round((bounds[i] - EXPECTED_WHITE[i]) / 16) for i in (0, 1)],
            )
        )
    return summarize(rows)


def hardware_measure(path):
    data = json.loads(path.read_text())
    baseline = data["baseline_white_top_left"]
    rows = []
    for r in data["rows"]:
        size = (r["white"][2] - r["white"][0], r["white"][3] - r["white"][1])
        rows.append(
            dict(
                frame=r["field"],
                white=r["white"],
                pose=r["pose"],
                centered=not r["displaced"],
                step=[round((r["white"][i] - baseline[i]) / size[i]) for i in (0, 1)],
            )
        )
    return summarize(rows)


def compare(sil, hardware):
    a, b = sil["post_resume_pose_steps"], hardware["post_resume_pose_steps"]
    compared = min(len(a), len(b))
    mismatches = [
        dict(pose_index=i, sil=a[i], hardware=b[i])
        for i in range(compared)
        if (a[i]["pose"], a[i]["step"]) != (b[i]["pose"], b[i]["step"])
    ]
    return dict(
        compared_pose_changes=compared,
        mismatch_count=len(mismatches),
        first_mismatch=mismatches[0] if mismatches else None,
        sil_recovers_during_motion=sil["centered_moving_fields_after_recovery"] > 0,
        hardware_recovers_during_motion=hardware[
            "centered_moving_fields_after_recovery"
        ]
        > 0,
        qualification="Diagnostic pose/position comparison; no cadence acceptance change.",
    )


def require_eventual_recovery(report):
    """Interim scope agreed by the user: see doc/minimal-fmv-release.md."""
    if report["pre_pause_displaced_fields"]:
        raise AssertionError("Flying Mattes: displaced square before pause")
    recovery = report["sustained_centering_start"]
    hold = report["final_hold_start"]
    if recovery is None or hold is None or recovery >= hold:
        raise AssertionError(
            "Flying Mattes: no sustained recovery during motion before final hold"
        )
    recovered = [r for r in report["rows"] if recovery <= r["frame"] < hold]
    if {r["pose"] for r in recovered} != {0, 1, 2, 3}:
        raise AssertionError(
            "Flying Mattes: recovery lacks a complete cycle of moving poses"
        )
    return recovery
