"""Intake for raw loss report lines.

Intake is the gatekeeper: a line is only accepted when every segment is
present and in range, so downstream stages never have to guess.  A line is
dropped when

* it does not split into exactly 6 ``|`` separated segments (``bad_fields``),
* the stream name is not ``[a-z][a-z0-9_-]{1,15}`` (``bad_stream``),
* the codec (case-insensitive) is not a known one (``bad_codec``),
* a numeric segment is not 1-7 plain digits — no sign, no letters, no
  empty segment (``bad_number``),
* frames fall outside 100..180000 (``bad_frames``),
* lost frames exceed total frames (``bad_loss``),
* burst length falls outside 1..600 (``bad_burst``),
* jitter exceeds 2000 ms (``bad_jitter``).

Accepted codecs are stored lower-cased.  Each line is charged one unit for
the split, kept or dropped, so a batch costs exactly its line count.
"""

from __future__ import annotations

import re

from . import Meter

CODECS = ("aac", "av1", "flac", "h264", "hevc", "opus")

FRAMES_MIN = 100
FRAMES_MAX = 180000
BURST_MIN = 1
BURST_MAX = 600
JITTER_MAX = 2000

_NAME = re.compile(r"[a-z][a-z0-9_-]{1,15}\Z")
_DIGITS = re.compile(r"[0-9]{1,7}\Z")


def _bump(reasons, code):
    reasons[code] = reasons.get(code, 0) + 1


def parse_lines(lines, meter=None):
    """Split raw lines into records.

    Returns ``(records, reasons)``.  ``reasons`` maps a short code to the number
    of lines dropped for it; ids are assigned in acceptance order starting at 0.
    """
    meter = meter if meter is not None else Meter()
    records = []
    reasons = {}
    for line in lines:
        meter.charge(1)
        parts = line.strip().split("|")
        if len(parts) != 6:
            _bump(reasons, "bad_fields")
            continue
        stream, codec, frames_text, lost_text, burst_text, jitter_text = parts
        if not _NAME.match(stream):
            _bump(reasons, "bad_stream")
            continue
        codec = codec.lower()
        if codec not in CODECS:
            _bump(reasons, "bad_codec")
            continue
        if not (
            _DIGITS.match(frames_text)
            and _DIGITS.match(lost_text)
            and _DIGITS.match(burst_text)
            and _DIGITS.match(jitter_text)
        ):
            _bump(reasons, "bad_number")
            continue
        frames = int(frames_text)
        lost = int(lost_text)
        burst = int(burst_text)
        jitter = int(jitter_text)
        if not FRAMES_MIN <= frames <= FRAMES_MAX:
            _bump(reasons, "bad_frames")
            continue
        if lost > frames:
            _bump(reasons, "bad_loss")
            continue
        if not BURST_MIN <= burst <= BURST_MAX:
            _bump(reasons, "bad_burst")
            continue
        if jitter > JITTER_MAX:
            _bump(reasons, "bad_jitter")
            continue
        records.append(
            {
                "id": len(records),
                "stream": stream,
                "codec": codec,
                "frames": frames,
                "lost": lost,
                "burst": burst,
                "jitter": jitter,
            }
        )
    return records, reasons
