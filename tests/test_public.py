"""Public checks for the sec22-loss-conceal-pipeline pipeline.

The batch below is generated deterministically so a failure is reproducible.
Nothing here measures a budget; it pins the contract the counted targets are
built on: what a batch reports about itself, what a hit looks like, how the
floor narrows a result, that the payload round-trips and that the summary
carries the documented fields.
"""

from __future__ import annotations

import json
import random
import re

from lcpipe import cache, index, pipeline, query

CODECS = ("aac", "av1", "flac", "h264", "hevc", "opus")
FRAMES = (1800, 3600, 9000, 18000, 54000, 180000)
LOST_PM = (0, 1, 3, 6, 12, 25, 60)
BURSTS = (1, 2, 4, 8, 16, 32, 64)
JITTERS = (0, 5, 20, 50, 120, 400)

FLOORS = (300, 500, 650, 800)
TIGHT_FLOORS = (100, 200, 300, 400, 500, 600, 700, 800)
LIMITS = (3, 5, 8, 12)

BUCKETS = index.BUCKETS
BUCKET_BY_NAME = index.BUCKET_BY_NAME

CORPUS = 200
BAD = 20
PLANS = 36
CAPACITY = 8

SCALE_CORPUS = 2000
SCALE_BAD = 200

BUCKET_KEY = "profile"
FLOOR_KEY = "min_score"
LIMIT_KEY = "limit"
HIT_KEY = "ms"
_VOCAB_FIELD = "codec"

_NAME = re.compile(r"[a-z][a-z0-9_-]{1,15}\Z")
_DIGITS = re.compile(r"[0-9]{1,7}\Z")
_INT = re.compile(r"-?[0-9]{1,7}\Z")


def make_lines(seed, n):
    """Deterministic batch of well formed loss report lines."""
    rng = random.Random(seed)
    lines = []
    for position in range(n):
        codec = rng.choice(CODECS)
        if rng.random() < 0.15:
            codec = codec.upper()
        frames = rng.choice(FRAMES)
        lost = rng.choice(LOST_PM) * frames // 1000
        lines.append(
            "s%04d|%s|%d|%d|%d|%d"
            % (
                position + 1,
                codec,
                frames,
                lost,
                rng.choice(BURSTS),
                rng.choice(JITTERS),
            )
        )
    return lines


def bad_lines():
    """Twenty malformed loss report lines, covering every rejection reason."""
    return [
        "not-a-loss-report",
        "s0001|opus|18000|900|8",
        "s0001|opus|18000|900|8|50|extra",
        "",
        "S0001|opus|18000|900|8|50",
        "0001|opus|18000|900|8|50",
        "s|opus|18000|900|8|50",
        "s0001|mp3|18000|900|8|50",
        "s0001||18000|900|8|50",
        "s0001|opusx|18000|900|8|50",
        "s0001|opus|99|90|8|50",
        "s0001|opus|abc|90|8|50",
        "s0001|opus|18000|18001|8|50",
        "s0001|opus|18000|-3|8|50",
        "s0001|opus|18000|900|0|50",
        "s0001|opus|18000|900|601|50",
        "s0001|opus|18000|900|8|-5",
        "s0001|opus|18000|900|8|2001",
        "s0001|opus|18000|900|8|1s",
        "s0001|opus|18000|900|8|",
    ]


def malformed_six():
    """One malformed line per rejection reason."""
    return [
        "not-a-loss-report",
        "S0002|opus|18000|900|8|50",
        "s0002|mp3|18000|900|8|50",
        "s0002|opus|18000|18001|8|50",
        "s0002|opus|18000|900|0|50",
        "s0002|opus|18000|900|8|2001",
    ]


def boundary_lines():
    """Well formed lines that sit on the documented edges."""
    return [
        "e001|opus|100|0|1|0",
        "e002|av1|180000|180000|600|2000",
        "e003|flac|100|100|600|0",
        "e004|hevc|180000|0|1|2000",
    ]


def batch_with_rejects(seed, total, bad):
    """A batch of ``total`` lines that carries ``bad`` malformed lines."""
    good = make_lines(seed, total - bad)
    half = len(good) // 2
    noisy = bad_lines() * (bad // len(bad_lines()))
    return good[:half] + noisy + good[half:]


def parse_reference(lines):
    """Independent reading of a batch, used as ground truth."""
    items = []
    for line in lines:
        parts = line.strip().split("|")
        if len(parts) != 6:
            continue
        stream, codec, frames_text, lost_text, burst_text, jitter_text = parts
        if not _NAME.match(stream):
            continue
        codec = codec.lower()
        if codec not in CODECS:
            continue
        if not _DIGITS.match(frames_text) or not _DIGITS.match(lost_text):
            continue
        if not _DIGITS.match(burst_text) or not _DIGITS.match(jitter_text):
            continue
        frames, lost = int(frames_text), int(lost_text)
        burst, jitter = int(burst_text), int(jitter_text)
        if not 100 <= frames <= 180000:
            continue
        if lost > frames:
            continue
        if not 1 <= burst <= 600:
            continue
        if jitter > 2000:
            continue
        items.append(
            {
                "id": len(items),
                "stream": stream,
                "codec": codec,
                "frames": frames,
                "lost": lost,
                "burst": burst,
                "jitter": jitter,
            }
        )
    return items


def ref_score(item, bucket):
    """Predicted concealment score for one loss report at one repair profile."""
    loss_pm = item["lost"] * 1000 // item["frames"]
    score = (
        bucket["base"]
        - (loss_pm * bucket["loss_weight"]) // 100
        - (item["burst"] * bucket["burst_weight"]) // 10
        - (item["jitter"] * bucket["jitter_weight"]) // 100
    )
    return min(1000, max(0, score))


def ref_feeds(item, bucket):
    """True when the repair profile takes this loss report."""
    return item["codec"] in bucket["codecs"]


def ref_hits(items, spec):
    bucket = BUCKET_BY_NAME[spec[BUCKET_KEY]]
    rows = []
    for item in items:
        if not ref_feeds(item, bucket):
            continue
        score = ref_score(item, bucket)
        if score < spec[FLOOR_KEY]:
            continue
        rows.append((score, item))
    rows.sort(key=lambda pair: (-pair[0], pair[1]["stream"]))
    return [
        {
            "id": item["stream"],
            BUCKET_KEY: bucket["name"],
            "score": score,
            HIT_KEY: item["jitter"],
        }
        for score, item in rows[: spec[LIMIT_KEY]]
    ]


def spec_of(bucket, floor, limit):
    return {BUCKET_KEY: bucket, FLOOR_KEY: floor, LIMIT_KEY: limit}


def make_plans(seed, n, limit=None):
    rng = random.Random(seed)
    floors = FLOORS if limit is None else TIGHT_FLOORS
    plans = []
    seen = set()
    attempts = 0
    while len(plans) < n:
        attempts += 1
        if attempts > 20000:
            raise ValueError("cannot build %d distinct plans" % n)
        spec = spec_of(
            rng.choice([bucket["name"] for bucket in BUCKETS]),
            rng.choice(floors),
            limit if limit is not None else rng.choice(LIMITS),
        )
        key = (spec[BUCKET_KEY], spec[FLOOR_KEY], spec[LIMIT_KEY])
        if key in seen:
            continue
        seen.add(key)
        plans.append(spec)
    return plans


def expected_indexed(items):
    total = 0
    for item in items:
        for bucket in BUCKETS:
            if ref_feeds(item, bucket):
                total += 1
    return total


def top_vocab(items, top=3):
    counts = {}
    for item in items:
        counts[item[_VOCAB_FIELD]] = counts.get(item[_VOCAB_FIELD], 0) + 1
    ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:top]
    return [[name, count] for name, count in ranked]


def f1(got, want):
    got_ids = {hit["id"] for hit in got}
    want_ids = {hit["id"] for hit in want}
    if not want_ids:
        return 1.0 if not got_ids else 0.0
    if not got_ids:
        return 0.0
    common = len(got_ids & want_ids)
    if not common:
        return 0.0
    precision = common / len(got_ids)
    recall = common / len(want_ids)
    return 2 * precision * recall / (precision + recall)


def ids(hits):
    return [hit["id"] for hit in hits]


EXPECTED_FIELDS = {
    "streams",
    "rejected",
    "reject_reasons",
    "total",
    "indexed",
    "plans",
    "candidates",
    "cache_hits",
    "cache_misses",
    "top_codecs",
    "version",
}


def test_batch_counts_clean_and_malformed():
    lines = make_lines(400, 40) + bad_lines()
    state = pipeline.build(lines)
    report = pipeline.summarize(state)
    assert report["streams"] == 40
    assert report["rejected"] == len(bad_lines())
    assert report["total"] == len(lines)
    assert sum(report["reject_reasons"].values()) == len(bad_lines())


def test_plan_shape_and_order():
    lines = make_lines(400 + 1, 60)
    state = pipeline.build(lines)
    spec = spec_of("p-none", 300, 5)
    answer = pipeline.plan(state, spec)
    assert answer["ok"] is True
    hits = answer["hits"]
    assert isinstance(hits, list) and len(hits) == 5
    for hit in hits:
        assert set(hit) == {"id", BUCKET_KEY, "score", HIT_KEY}
        assert isinstance(hit["id"], str)
        assert hit[BUCKET_KEY] == "p-none"
        assert isinstance(hit["score"], int) and not isinstance(hit["score"], bool)
        assert isinstance(hit[HIT_KEY], int) and not isinstance(hit[HIT_KEY], bool)
    order = [(-hit["score"], hit["id"]) for hit in hits]
    assert order == sorted(order)


def test_score_floor_narrows_result():
    lines = make_lines(400 + 2, 80)
    items = parse_reference(lines)
    state = pipeline.build(lines)
    for spec in (
        spec_of("p-none", 300, 4),
        spec_of("p-fec", 500, 3),
        spec_of("p-retx", 650, 6),
    ):
        got = ids(pipeline.plan(state, spec)["hits"])
        want = ids(ref_hits(items, spec))
        assert got == want, spec


def test_serialized_payload_roundtrips():
    lines = make_lines(400 + 3, 60) + bad_lines()
    items = parse_reference(lines)
    state = pipeline.build(lines)
    data = index.serialize(state["index"])
    assert isinstance(data, bytes) and data
    restored = index.deserialize(data)
    assert index.serialize(restored) == data
    for spec in (
        spec_of("p-none", 300, 4),
        spec_of("p-fec", 500, 2),
        spec_of("p-retx", 650, 6),
    ):
        from_copy = query.run(restored, cache.Cache(8), spec)
        assert ids(from_copy) == ids(ref_hits(items, spec)), spec


def test_summary_schema_and_rendered_text():
    lines = make_lines(400 + 4, 50)
    state = pipeline.build(lines)
    assert pipeline.plan(state, spec_of("p-none", 300, 3))["ok"] is True
    report = pipeline.summarize(state)
    assert set(report) == EXPECTED_FIELDS
    assert report["version"] == "1"
    assert report["plans"] == 1
    assert report["streams"] == 50
    assert report["indexed"] == expected_indexed(parse_reference(lines))
    rendered = pipeline.text(state)
    parsed = json.loads(rendered)
    assert parsed == report
    assert parsed["top_codecs"]
    for entry in parsed["top_codecs"]:
        assert isinstance(entry, list) and len(entry) == 2
        assert isinstance(entry[0], str) and isinstance(entry[1], int)
