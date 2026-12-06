"""Uncover contracts observed only through guest UART and rendered video."""
from hashlib import sha256
import json
from pathlib import Path

from .fmv_serial import parse_log, compare_capture

# Application observations from the instrumented real-card normal-v2 and
# single-step-v1 recordings. An uninstrumented hardware repeat remains pending.
EXPECTED_COMMON = {
    'first_buf_picture': 0,
    'first_buf_pinf': 0,
    'eos_signals': 1,
    'eoi_signals': 1,
    'nis_signals': 1,
    'buf_signals': 1,
    'lpd_signals': 0,
    'image': 0x010800bc,
}
EXPECTED = {
    'normal': dict(EXPECTED_COMMON, delivered_buf_precedes_pic=None,
                   pic_count=0, pic_signals=0, picture=0),
    'single': dict(EXPECTED_COMMON, delivered_buf_precedes_pic=True,
                   pic_count=1, pic_signals=1, picture=0x010800bc),
}
IMAGE_SHA256 = {
    'normal': '9ddf130c97a977ad9c85b34306d45c7727468ffc374ca9869625598fa854ccef',
    'single': 'af14ab56d565882dffec365794f3301eac9dd024c7728d2424cc124d6b95ab0e',
}
# Pixel fingerprint of the known visible SIL output, not an analog hardware oracle.
VISIBLE_ROI = (316, 104, 1372, 856)
VISIBLE_SIZE = (1920, 1248)
VISIBLE_SHA256 = '01ce19b135d096e68adc93801dbc831f4e1840b56747e3e5cafc174c5844aacc'


def verify_image(speed, path):
    expected=IMAGE_SHA256[speed]
    if sha256(Path(path).read_bytes()).hexdigest()!=expected:
        raise ValueError(f'Uncover {speed}: image differs from the shared Nobelia artifact: {path}')


def visible_picture(machine):
    from PIL import Image
    for _,path in sorted(machine.images.items(),reverse=True):
        with Image.open(path) as frame:
            if frame.size == VISIBLE_SIZE and sha256(frame.convert('RGB').crop(VISIBLE_ROI).tobytes()).hexdigest() == VISIBLE_SHA256:
                return True
    return False


def check_events(machine, *, speed):
    capture=parse_log((machine.output_dir/'uartlog').read_text(errors='replace'),require_test_end=True)
    if capture['speed']!=speed or capture['transport']!='cd':
        raise ValueError('wrong Uncover playback speed or transport')
    checks=compare_capture(capture,EXPECTED[speed])
    if speed=='normal':
        visible=visible_picture(machine)
        checks.append(dict(observation='normal_picture_visible_without_pic',expected=True,actual=visible,passed=visible))
    report=dict(speed=speed,passed=all(c['passed'] for c in checks),checks=checks,capture=capture,
                evidence='guest serial output and rendered video only')
    destination=machine.stdout_path.parent
    (destination/'uncover-events.json').write_text(json.dumps(report,indent=2)+'\n')
    failures=[f"{c['observation']}: hardware={c['expected']} observed={c['actual']}" for c in checks if not c['passed']]
    if failures:raise AssertionError(f'Uncover {speed}: '+'; '.join(failures))
    obs=capture['observations']
    print(f"Uncover {speed} passed: {len(checks)} hardware comparisons; complete 120-blank serial capture, "
          f"PIC={obs['pic_count']}, BUF={obs['buf_signals']}, LPD={obs['lpd_signals']}; no RAM extraction")
