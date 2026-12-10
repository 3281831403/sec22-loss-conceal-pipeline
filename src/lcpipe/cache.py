"""Bounded store for assembled concealment plan results.

The key of an entry is the repair profile and the limit: the two things that
decide how long a result list may be.  When the store is full the oldest
resident is dropped, so a burst of distinct concealment plans cannot grow it
without bound and the eviction order stays reproducible from run to run.
A capacity of zero turns the store off entirely: nothing is admitted.

Values are handed back exactly as they were stored; callers must treat them
as read-only."""

from __future__ import annotations


class Cache:
    """A small key/value store with a bounded resident count."""

    def __init__(self, capacity=8):
        self.capacity = max(0, int(capacity))
        self._data = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key_of(spec):
        return (spec.get("profile"), spec.get("limit"))

    def get(self, spec):
        key = self.key_of(spec)
        if key in self._data:
            self.hits += 1
            return self._data[key]
        self.misses += 1
        return None

    def put(self, spec, value):
        if self.capacity <= 0:
            return
        key = self.key_of(spec)
        if key not in self._data:
            while len(self._data) >= self.capacity:
                self._data.pop(next(iter(self._data)))
        self._data[key] = value

    def stats(self):
        return {"hits": self.hits, "misses": self.misses, "size": len(self._data)}

    def keys(self):
        return sorted(self._data, key=repr)
