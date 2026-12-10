"""concealment plan validation and result assembly.

Validation is strict: a plan carries exactly ``profile``, ``min_score`` and
``limit``; the profile must be a known repair profile, the floor an integer
in 0..1000 and the limit an integer in 1..50.  Anything else is turned away
before it can touch the store, the stats or the meter.

Assembly walks only the posting list of the requested repair profile,
orders the candidates best first (ties broken by stream name so the answer
is stable), and applies the floor before trimming to the limit.  The
assembled, still-unfiltered list is what goes into the store, so every
floor and limit over the same profile and limit sees the same candidates.

A miss is charged one unit per emitted hit; a store hit is charged nothing.
"""

from __future__ import annotations

from . import Meter
from . import index as index_mod

QUALITY_MAX = 1000
LIMIT_MAX = 50

_FIELDS = ("profile", "min_score", "limit")

_NAME_FIELD = "stream"


def validate(spec):
    """Return ``(ok, reason)`` for a concealment plan."""
    if not isinstance(spec, dict):
        return False, "bad_spec"
    if set(spec) != set(_FIELDS):
        return False, "bad_keys"
    profile = spec["profile"]
    if not isinstance(profile, str) or profile not in index_mod.BUCKET_BY_NAME:
        return False, "bad_bucket"
    floor = spec["min_score"]
    if isinstance(floor, bool) or not isinstance(floor, int):
        return False, "bad_floor"
    if not 0 <= floor <= QUALITY_MAX:
        return False, "bad_floor"
    limit = spec["limit"]
    if isinstance(limit, bool) or not isinstance(limit, int):
        return False, "bad_limit"
    if not 1 <= limit <= LIMIT_MAX:
        return False, "bad_limit"
    return True, ""


def _hit(record, name, score):
    return {
        "id": record[_NAME_FIELD],
        "profile": name,
        "score": int(score),
        "ms": int(record["jitter"]),
    }


def run(index, cache, spec, meter=None):
    """Assemble the hits for a concealment plan."""
    meter = meter if meter is not None else Meter()
    name = spec["profile"]
    limit = spec["limit"]
    floor = spec["min_score"]

    cached = cache.get(spec)
    miss = cached is None
    if miss:
        bucket = index_mod.BUCKET_BY_NAME[name]
        records = index["records"]
        rows = []
        for record_id in index["postings"][name]:
            record = records[record_id]
            rows.append(_hit(record, name, index_mod.score_of(record, bucket)))
        rows.sort(key=lambda hit: (-hit["score"], hit["id"]))
        cache.put(spec, rows)
        cached = rows
    hits = [hit for hit in cached if hit["score"] >= floor][:limit]
    if miss:
        meter.charge(len(hits))
    return hits
