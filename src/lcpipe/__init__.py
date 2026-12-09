"""Loss report pipeline.

Stages talk to each other through plain dicts.  The shapes below are part of the
public contract and must stay stable:

    Record = {"stream": str, "codec": str, "frames": int, "lost": int, "burst": int, "jitter": int}
    Hit    = {"id": str, "profile": str, "score": int, "ms": int}
    Spec   = {"profile": str, "min_score": int, "limit": int}
    State  = see :mod:`lcpipe.pipeline`

The repair profiles are ``p-none``, ``p-plc``, ``p-fec``, ``p-retx``, ``p-hybrid``; the table lives in :mod:`lcpipe.index`.

Work is accounted in abstract units.  Every stage charges a unit for each item
it touches (a loss report line, a filed loss report, a posting entry, an emitted hit).
When a caller supplies a meter the stage charges that one, otherwise it charges
a throw-away meter; that keeps the accounting free of module level state and
reproducible from run to run.
"""

__all__ = ["Meter", "__version__"]

__version__ = "1"


class Meter:
    """Accumulates abstract work units."""

    __slots__ = ("ops",)

    def __init__(self):
        self.ops = 0

    def charge(self, units=1):
        units = int(units)
        if units > 0:
            self.ops += units

    def reset(self):
        self.ops = 0

    def __repr__(self):  # pragma: no cover - debugging aid
        return "Meter(ops=%d)" % self.ops
