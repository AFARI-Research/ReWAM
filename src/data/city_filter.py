from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import TypeVar


NUPLAN_CITIES = frozenset(
    {
        "us-ma-boston",
        "us-nv-las-vegas-strip",
        "us-pa-pittsburgh-hazelwood",
        "sg-one-north",
    }
)
T = TypeVar("T")


class CityFilter:
    def __init__(
        self,
        include_cities: list[str] | None = None,
        exclude_cities: list[str] | None = None,
    ) -> None:
        self.include = self._validate(include_cities, "include_cities")
        self.exclude = self._validate(exclude_cities, "exclude_cities")
        if self.include is not None and self.include & (self.exclude or set()):
            raise ValueError("include_cities and exclude_cities must not overlap")
        self.enabled = self.include is not None or self.exclude is not None

    @staticmethod
    def _validate(cities: list[str] | None, name: str) -> set[str] | None:
        if cities is None:
            return None
        if not isinstance(cities, (list, tuple)) or not cities:
            raise ValueError(f"{name} must be a non-empty list of map_location names")
        if any(not isinstance(city, str) for city in cities):
            raise ValueError(f"{name} must contain strings")
        unknown = set(cities) - NUPLAN_CITIES
        if unknown:
            raise ValueError(f"Unknown {name}: {sorted(unknown)}")
        return set(cities)

    def filter(
        self, items: list[T], city_for: Callable[[T], str], label: str
    ) -> list[T]:
        if not self.enabled:
            return items
        before = Counter()
        after = Counter()
        kept = []
        for item in items:
            city = city_for(item)
            if not isinstance(city, str) or city not in NUPLAN_CITIES:
                raise ValueError(f"Missing or unknown map_location in {label}: {city!r}")
            before[city] += 1
            if self.include is not None and city not in self.include:
                continue
            if self.exclude is not None and city in self.exclude:
                continue
            after[city] += 1
            kept.append(item)
        if not kept:
            raise ValueError(
                f"No samples remain after city filtering {label}: "
                f"include={self.include}, exclude={self.exclude}, before={dict(before)}"
            )
        print(
            f"[CityFilter] {label}: {len(items)} -> {len(kept)}; "
            f"before={dict(sorted(before.items()))}; after={dict(sorted(after.items()))}",
            flush=True,
        )
        return kept
