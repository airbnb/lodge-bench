"""In-memory stays database: immutable catalog + mutable per-episode reservations.

Deterministic and offline. The catalog is loaded from the generated JSON; reservations start
empty and are mutated by the reservation tools during an episode.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from .gazetteer import Gazetteer


def _nights(checkin: str, checkout: str) -> int:
    ci = date.fromisoformat(checkin)
    co = date.fromisoformat(checkout)
    return (co - ci).days


def _date_range(checkin: str, checkout: str) -> list[str]:
    from datetime import timedelta

    ci = date.fromisoformat(checkin)
    n = _nights(checkin, checkout)
    return [(ci + timedelta(days=i)).isoformat() for i in range(n)]


class StaysDB:
    def __init__(self, catalog_path: str | Path):
        path = catalog_path
        catalog = json.loads(Path(path).read_text())
        self.listings: dict[str, dict] = {rec["listing_id"]: rec for rec in catalog}
        self.reservations: dict[str, dict] = {}
        # Optional place lookup (``gazetteer.json`` beside the catalog); only the ``find_places`` tool reads it.
        gaz = Path(path).with_name("gazetteer.json")
        self.gazetteer = Gazetteer.from_path(gaz) if gaz.exists() else None
        self._res_counter = 0
        # Per-episode calendar state: listing_id -> set of blocked night dates. The static catalog
        # carries a flat availability rule (nightly_price + min/max_nights); every date is bookable
        # until a reservation blocks it this episode. Starts empty; a fresh StaysDB = fresh calendar.
        self._blocked: dict[str, set[str]] = {}

    def get(self, listing_id: str) -> dict | None:
        return self.listings.get(listing_id)

    def new_reservation_id(self) -> str:
        self._res_counter += 1
        return f"reservation_{self._res_counter:06d}"

    def set_status(self, listing_id: str, checkin: str, checkout: str, status: str) -> None:
        """Block (status != 'available') or free ('available') every night in [checkin, checkout)."""
        blocked = self._blocked.setdefault(listing_id, set())
        for day in _date_range(checkin, checkout):
            if status == "available":
                blocked.discard(day)
            else:
                blocked.add(day)

    def availability_for(self, listing_id: str, checkin: str, checkout: str) -> dict:
        """Whether the full [checkin, checkout) range is bookable, with per-night prices.

        Availability = the listing's flat rule (nightly_price, min/max_nights) minus any nights
        blocked this episode. Returns {available, nights, min_nights, nightly_prices, reason}.
        """
        rec = self.listings.get(listing_id)
        if rec is None:
            return {"available": False, "reason": "unknown_listing"}
        nights = _nights(checkin, checkout)
        if nights <= 0:
            return {"available": False, "reason": "checkout_not_after_checkin"}
        rule = rec["availability"]
        min_nights = rule.get("min_nights", 1)
        max_nights = rule.get("max_nights")
        blocked = self._blocked.get(listing_id, set())
        for day in _date_range(checkin, checkout):
            if day in blocked:
                return {"available": False, "nights": nights, "reason": f"booked:{day}"}
        if nights < min_nights:
            return {
                "available": False,
                "nights": nights,
                "min_nights": min_nights,
                "reason": "below_min_nights",
            }
        if max_nights is not None and nights > max_nights:
            return {
                "available": False,
                "nights": nights,
                "max_nights": max_nights,
                "reason": "above_max_nights",
            }
        return {
            "available": True,
            "nights": nights,
            "min_nights": min_nights,
            "nightly_prices": [rule["nightly_price"]] * nights,
        }
