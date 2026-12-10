"""concealment score estimates and repair profile postings.

Every accepted loss report is filed under each repair profile that can take
its codec, so a concealment plan can walk the short list for its repair
profile instead of the whole batch.  The estimate is the share of the repair
profile baseline the source reaches, worked out from the loss report
numbers: loss per mille, burst length and jitter each pull the baseline
down, and the result is clamped to 0..1000.

Serialisation writes a compact deterministic binary layout: the same batch
always lands on exactly the same bytes, and the postings are rebuilt from
the records on the way back in instead of being written out twice.

One unit is charged per placement."""

from __future__ import annotations

import struct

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

_MAGIC = b"LCP1"

# Codec vocabulary in first-seen bucket order; intake guarantees every
# accepted record carries one of these, so one byte per record is enough.
_CODEC_VOCAB = tuple(
    dict.fromkeys(codec for bucket in BUCKETS for codec in bucket["codecs"])
)


def score_of(record, bucket):
    """Predicted concealment score for one loss report at one repair profile."""
    frames = record["frames"] or 1
    loss_pm = record["lost"] * 1000 // frames
    score = (
        bucket["base"]
        - (loss_pm * bucket["loss_weight"]) // 100
        - (record["burst"] * bucket["burst_weight"]) // 10
        - (record["jitter"] * bucket["jitter_weight"]) // 100
    )
    return min(QUALITY_MAX, max(0, score))


def feeds(record, bucket):
    """True when the repair profile can take this loss report."""
    return record["codec"] in bucket["codecs"]


def _postings_for(records, meter=None):
    """File every record under each repair profile that takes it."""
    meter = meter if meter is not None else Meter()
    postings = {bucket["name"]: [] for bucket in BUCKETS}
    for record in records:
        for bucket in BUCKETS:
            if not feeds(record, bucket):
                continue
            meter.charge(1)
            postings[bucket["name"]].append(record["id"])
    return postings


def _structure(records, postings):
    return {
        "records": list(records),
        "buckets": [dict(bucket) for bucket in BUCKETS],
        "postings": postings,
        "indexed": sum(len(ids) for ids in postings.values()),
    }


def build(records, meter=None):
    """File every loss report under the repair profiles that take it."""
    return _structure(records, _postings_for(records, meter=meter))


def serialize(index):
    """Write the index out as bytes.

    Layout: magic ``LCP1``, a big-endian uint32 record count, then per
    record a length-prefixed stream name, a one-byte codec vocabulary index,
    3-byte frames, 3-byte lost, 2-byte burst and 2-byte jitter.  Postings
    are derived from the records on deserialise, so they are not stored.
    """
    records = index["records"]
    out = bytearray(_MAGIC)
    out += struct.pack(">I", len(records))
    for record in records:
        stream = record["stream"].encode("utf-8")
        out += struct.pack(">B", len(stream)) + stream
        out += struct.pack(">B", _CODEC_VOCAB.index(record["codec"]))
        out += record["frames"].to_bytes(3, "big")
        out += record["lost"].to_bytes(3, "big")
        out += struct.pack(">HH", record["burst"], record["jitter"])
    return bytes(out)


def deserialize(data):
    """Rebuild an index from :func:`serialize` output."""
    if len(data) < 8 or bytes(data[:4]) != _MAGIC:
        raise ValueError("unknown index payload")
    (count,) = struct.unpack(">I", data[4:8])
    pos = 8
    records = []
    for _ in range(count):
        size = data[pos]
        pos += 1
        stream = bytes(data[pos:pos + size]).decode("utf-8")
        pos += size
        codec = _CODEC_VOCAB[data[pos]]
        pos += 1
        frames = int.from_bytes(data[pos:pos + 3], "big")
        pos += 3
        lost = int.from_bytes(data[pos:pos + 3], "big")
        pos += 3
        burst, jitter = struct.unpack(">HH", data[pos:pos + 4])
        pos += 4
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
    return _structure(records, _postings_for(records))
