"""concealment score estimates and repair profile postings.

Every accepted loss report is filed under every repair profile, so a
concealment plan can walk the short list for its repair profile instead of the
whole batch.  The estimate is the share of the repair profile baseline the
source reaches, worked out from the loss report numbers.

Serialisation writes the whole structure out as JSON with one space of
indentation: easy to inspect by hand, which matters while the table is still
moving.

One unit is charged per placement."""

from __future__ import annotations

import json
import time

from . import Meter

BUCKETS = (
    {"name": "p-none", "base": 950, "loss_weight": 800, "burst_weight": 40,
     "jitter_weight": 40, "latency": 0,
     "codecs": ("aac", "av1", "flac", "h264", "hevc", "opus")},
    {"name": "p-plc", "base": 930, "loss_weight": 400, "burst_weight": 25,
     "jitter_weight": 25, "latency": 20,
     "codecs": ("aac", "av1", "flac", "h264", "hevc", "opus")},
    {"name": "p-fec", "base": 920, "loss_weight": 220, "burst_weight": 14,
     "jitter_weight": 12, "latency": 45,
     "codecs": ("aac", "av1", "h264", "hevc", "opus")},
    {"name": "p-retx", "base": 900, "loss_weight": 160, "burst_weight": 9,
     "jitter_weight": 7, "latency": 120,
     "codecs": ("aac", "h264", "hevc", "opus")},
    {"name": "p-hybrid", "base": 940, "loss_weight": 90, "burst_weight": 5,
     "jitter_weight": 5, "latency": 90,
     "codecs": ("av1", "h264", "hevc", "opus")},
)

BUCKET_BY_NAME = {bucket["name"]: bucket for bucket in BUCKETS}

QUALITY_MAX = 1000

FIELDS = ("stream", "codec", "frames", "lost", "burst", "jitter")
_NAME_FIELD = "stream"
_NUM_FIELDS = ("frames", "lost", "burst", "jitter")
_VOCAB_FIELD = "codec"

_MAGIC = "LCP1"


def score_of(record, bucket):
    """Predicted concealment score for one loss report at one repair profile."""
    frames = record["frames"] or 1
    loss_pm = record["lost"] * 1000 // frames
    score = bucket["base"] - (loss_pm * bucket["loss_weight"]) // 100
    return round(float(score), 3)


def feeds(record, bucket):
    """True when the repair profile can take this loss report."""
    return record["codec"] in bucket["codecs"]


def _structure(records, postings):
    return {
        "records": list(records),
        "buckets": [dict(bucket) for bucket in BUCKETS],
        "postings": postings,
        "indexed": sum(len(ids) for ids in postings.values()),
    }


def build(records, meter=None):
    """File every loss report under every repair profile; one unit per placement."""
    meter = meter if meter is not None else Meter()
    postings = {bucket["name"]: [] for bucket in BUCKETS}
    for record in records:
        for bucket in BUCKETS:
            meter.charge(1)
            postings[bucket["name"]].append(record["id"])
    return _structure(records, postings)


def serialize(index):
    """Write the index out as bytes."""
    payload = {
        "magic": _MAGIC,
        "written_at": round(time.time(), 6),
        "records": index["records"],
        "postings": index["postings"],
    }
    return json.dumps(payload, indent=1).encode("utf-8")


def deserialize(data):
    """Rebuild an index from :func:`serialize` output."""
    payload = json.loads(data.decode("utf-8"))
    if payload.get("magic") != _MAGIC:
        raise ValueError("unknown index payload")
    postings = {name: list(ids) for name, ids in payload["postings"].items()}
    return _structure(payload["records"], postings)
