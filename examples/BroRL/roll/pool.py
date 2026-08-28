from __future__ import annotations

import itertools
from dataclasses import dataclass


@dataclass(frozen=True)
class RollEndpoint:
    base_url: str
    capacity_hint: int = 1


class RollServicePool:
    def __init__(self, addrs: tuple[str, ...]) -> None:
        if not addrs:
            raise ValueError("at least one ROLL address is required")
        self._items = [RollEndpoint(x.rstrip("/")) for x in addrs]
        self._rr = itertools.count()

    def choose(self, _: dict | None = None) -> RollEndpoint:
        return self._items[next(self._rr) % len(self._items)]
