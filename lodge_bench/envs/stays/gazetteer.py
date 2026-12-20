"""A small gazetteer over the catalog's localities, for the optional ``find_places`` agent tool.

The file (``gazetteer.json`` next to ``catalog.json``) lists each catalog locality with coordinates and its
administrative region, plus any anchor place that tasks start from. The tool answers two questions: which
localities with listings lie inside a named region, and which lie near a named town. It never returns a
locality that has no listings, and it does not know which locality a task targets.
"""

from __future__ import annotations

import collections
import json
import math
import re
import unicodedata
from pathlib import Path

_SUFFIX = re.compile(
    r"\b(region|province|district|county|state|prefecture|governorate|department|area|city"
    r"|municipality|metropolitan)\b"
)


def _norm(s: str) -> str:
    s = "".join(
        c for c in unicodedata.normalize("NFKD", str(s).lower()) if not unicodedata.combining(c)
    )
    return re.sub(r"\s+", " ", s).strip()


def _region_key(s: str) -> str:
    return _norm(_SUFFIX.sub("", _norm(s)))


def _km(a: tuple[float, float], b: tuple[float, float]) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = (
        math.sin((la2 - la1) / 2) ** 2
        + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    )
    return 6371 * 2 * math.asin(math.sqrt(h))


class Gazetteer:
    def __init__(self, data: dict):
        self.localities = list(data["localities"].values())
        self.anchors = list(data.get("anchors", {}).values())
        self._by_region: dict[str, list[dict]] = collections.defaultdict(list)
        for loc in self.localities:
            self._by_region[_region_key(loc["admin"])].append(loc)

    @classmethod
    def from_path(cls, path: str | Path) -> "Gazetteer":
        return cls(json.loads(Path(path).read_text()))

    def find_places(self, place: str, radius_km: float = 60.0, limit: int = 12) -> dict:
        """Look up ``place``; a trailing country or region ("Andijan Region, Uzbekistan") is tolerated."""
        parts = [p.strip() for p in str(place).split(",") if p.strip()] or [str(place)]
        result = self._find(parts[0], radius_km, limit)
        for extra in parts[1:]:
            if "error" not in result:
                break
            result = self._find(extra, radius_km, limit)
        return result if "error" not in result else {"error": "unknown_place", "place": place}

    def _find(self, place: str, radius_km: float, limit: int) -> dict:
        key = _region_key(place)
        if key in self._by_region:
            locs = self._by_region[key]
            centre = (
                sum(x["lat"] for x in locs) / len(locs),
                sum(x["lon"] for x in locs) / len(locs),
            )
            locs = sorted(locs, key=lambda x: _km(centre, (x["lat"], x["lon"])))
            return {
                "type": "region",
                "place": place,
                "localities": [{"city": x["city"], "country": x["cc"]} for x in locs[:limit]],
            }
        hits = [x for x in self.localities + self.anchors if _norm(x["city"]) == _norm(place)]
        if not hits:
            return {"error": "unknown_place", "place": place}
        a = hits[0]
        near = sorted(
            (
                (_km((a["lat"], a["lon"]), (x["lat"], x["lon"])), x)
                for x in self.localities
                if x["cc"] == a["cc"]
            ),
            key=lambda t: t[0],
        )
        near = [(d, x) for d, x in near if d <= radius_km][:limit]
        return {
            "type": "locality",
            "place": place,
            "within_km": radius_km,
            "localities": [
                {"city": x["city"], "country": x["cc"], "distance_km": round(d, 1)} for d, x in near
            ],
        }
