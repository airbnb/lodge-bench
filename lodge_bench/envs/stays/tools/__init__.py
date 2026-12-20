"""Stays tool implementations (deterministic).

Pure-ish functions over a StaysDB. Read/quote tools (search_listings, get_listing_details,
check_availability, quote_reservation) don't mutate; reservation tools (create/get/cancel)
mutate db.reservations and the per-episode blocked-nights calendar (db._blocked). All
deterministic and offline.
"""

from __future__ import annotations

import re
import unicodedata

from ..db import StaysDB

# Latin chars NFKD does not decompose to ASCII (ß, ı, ø, ...), folded so the city key stays ASCII.
_CITY_CHAR_MAP = str.maketrans(
    {
        "ß": "ss",
        "ı": "i",
        "ø": "o",
        "ł": "l",
        "đ": "d",
        "ð": "d",
        "þ": "th",
        "æ": "ae",
        "œ": "oe",
        "ə": "e",
    }
)


def _bare_city(c: str | None) -> str:
    """A city name folded to a canonical match key: drop a trailing ', State/Country' qualifier, strip
    accents (NFKD), map the few non-decomposing Latin chars, lowercase, and collapse punctuation /
    whitespace to single spaces. Makes the deterministic city filter forgiving of surface formatting
    (São Paulo == Sao Paulo, Noyal-Pontivy == Noyal Pontivy) without fuzzy matching — the agent must
    still name the right city; only the spelling form is normalized (exact compare after folding)."""
    s = (c or "").split(",")[0].lower()
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    s = s.translate(_CITY_CHAR_MAP)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def search_listings(
    db: StaysDB,
    checkin: str,
    checkout: str,
    guests: int = 1,
    city: str | None = None,
    max_price_per_night: float | None = None,
    room_type: str | None = None,
    required_amenities: list[str] | None = None,
    flexible_cancellation: bool | None = None,
    instant_bookable: bool | None = None,
    pets_allowed: bool | None = None,
    limit: int = 20,
) -> list[dict]:
    """Search available listings for a date range and party, filtered and deterministically ranked.

    Filters: location (city), full-range availability + stay limits, capacity, price cap, room type,
    required amenities, and booking policies — ``flexible_cancellation`` (cancellation policy is
    "flexible"), ``instant_bookable`` (booking method is "instant"), ``pets_allowed``. Ranked by rating
    desc (null rating last), then nightly price asc, then listing_id asc (stable). Returns compact
    summaries. The ``city`` filter matches on the bare city token, so 'Ocean City, MD' matches the
    catalog city 'Ocean City'.
    """
    req_amen = set(required_amenities or [])
    city_key = _bare_city(city)
    rows = []
    for lid, rec in db.listings.items():
        d = rec["listing_details"]
        loc = d["location"]
        if city and _bare_city(loc["city"]) != city_key:
            continue
        if room_type and d["room_type"] != room_type:
            continue
        if d["max_guests"] < guests:
            continue
        if req_amen and not req_amen.issubset(set(d["amenities"])):
            continue
        avail = db.availability_for(lid, checkin, checkout)
        if not avail["available"]:
            continue
        nightly = avail["nightly_prices"][0]
        if max_price_per_night is not None and nightly > max_price_per_night:
            continue
        pol = rec.get("policies") or {}
        if flexible_cancellation and pol.get("cancellation_policy_id") != "flexible":
            continue
        if instant_bookable and pol.get("booking_method") != "instant":
            continue
        if pets_allowed and not pol.get("pets_allowed"):
            continue
        rows.append(
            {
                "listing_id": lid,
                "title": d["title"],
                "city": loc["city"],
                "room_type": d["room_type"],
                "property_type": d["property_type"],
                "max_guests": d["max_guests"],
                "bedrooms": d["bedrooms"],
                "nightly_price": nightly,
                "currency": rec["pricing"]["currency"],
                "rating": d["quality"]["rating"],
            }
        )
    rows.sort(
        key=lambda r: (
            -(r["rating"] if r["rating"] is not None else -1.0),
            r["nightly_price"],
            r["listing_id"],
        )
    )
    return rows[:limit]


def get_listing_details(db: StaysDB, listing_id: str) -> dict:
    """Full agent-visible record for one listing (details, pricing, policies). No calendar dump."""
    rec = db.get(listing_id)
    if rec is None:
        return {"error": "unknown_listing", "listing_id": listing_id}
    return {
        "listing_id": listing_id,
        "listing_details": rec["listing_details"],
        "pricing": rec["pricing"],
        "policies": rec["policies"],
    }


def check_availability(db: StaysDB, listing_id: str, checkin: str, checkout: str) -> dict:
    """Whether [checkin, checkout) is bookable for the listing, with per-night prices."""
    return {
        "listing_id": listing_id,
        "checkin": checkin,
        "checkout": checkout,
        **db.availability_for(listing_id, checkin, checkout),
    }


def quote_reservation(
    db: StaysDB, listing_id: str, checkin: str, checkout: str, guests: int = 1
) -> dict:
    """Itemized quote for a stay. Returns an error dict if not bookable.

    total = accommodation (sum of nightly prices) plus any fee fields present in `pricing`.
    The data-driven catalog carries only the nightly price (in availability) + currency, so a quote
    is accommodation-only; if a future source populates cleaning_fee / service_fee_rate / tax_rate,
    they are added here (service_fee = accommodation * service_fee_rate,
    tax = (accommodation + cleaning_fee) * tax_rate).
    """
    rec = db.get(listing_id)
    if rec is None:
        return {"error": "unknown_listing", "listing_id": listing_id}
    avail = db.availability_for(listing_id, checkin, checkout)
    if not avail["available"]:
        return {"error": "unavailable", "listing_id": listing_id, "reason": avail.get("reason")}

    pricing = rec["pricing"]

    def money(x: float) -> float:
        return round(x, 2)

    accommodation = money(sum(avail["nightly_prices"]))
    line_items = {"accommodation": accommodation}
    if "cleaning_fee" in pricing:
        line_items["cleaning_fee"] = money(pricing["cleaning_fee"])
    if "service_fee_rate" in pricing:
        line_items["service_fee"] = money(accommodation * pricing["service_fee_rate"])
    if "tax_rate" in pricing:
        base = accommodation + line_items.get("cleaning_fee", 0)
        line_items["tax"] = money(base * pricing["tax_rate"])
    return {
        "listing_id": listing_id,
        "checkin": checkin,
        "checkout": checkout,
        "nights": avail["nights"],
        "guests": guests,
        "fits_guests": guests <= rec["listing_details"]["max_guests"],
        "currency": pricing.get("currency", "USD"),
        "line_items": line_items,
        "total": money(sum(line_items.values())),
    }


def create_reservation(
    db: StaysDB, listing_id: str, checkin: str, checkout: str, guests: int = 1
) -> dict:
    """Book a stay: validate + quote, mark the nights unavailable, and record the reservation.

    Returns an error dict (unknown_listing / unavailable / over_capacity) without mutating state
    if the stay isn't bookable. On success returns the confirmed reservation with its price snapshot.
    """
    q = quote_reservation(db, listing_id, checkin, checkout, guests)
    if "error" in q:
        return q
    if not q["fits_guests"]:
        return {"error": "over_capacity", "listing_id": listing_id, "guests": guests}

    reservation_id = db.new_reservation_id()
    db.set_status(listing_id, checkin, checkout, "booked")
    reservation = {
        "reservation_id": reservation_id,
        "listing_id": listing_id,
        "checkin": checkin,
        "checkout": checkout,
        "nights": q["nights"],
        "guests": guests,
        "status": "confirmed",
        "currency": q["currency"],
        "line_items": q["line_items"],
        "total": q["total"],
    }
    db.reservations[reservation_id] = reservation
    return reservation


def get_reservation(db: StaysDB, reservation_id: str) -> dict:
    """Look up a reservation made this episode."""
    res = db.reservations.get(reservation_id)
    if res is None:
        return {"error": "unknown_reservation", "reservation_id": reservation_id}
    return res


def cancel_reservation(db: StaysDB, reservation_id: str) -> dict:
    """Cancel a confirmed reservation, freeing its nights back to available. Idempotent."""
    res = db.reservations.get(reservation_id)
    if res is None:
        return {"error": "unknown_reservation", "reservation_id": reservation_id}
    if res["status"] != "cancelled":
        db.set_status(res["listing_id"], res["checkin"], res["checkout"], "available")
        res["status"] = "cancelled"
    return res


# --- Fine-grained PDP fetch tools (per-field projections of get_listing_details) ---
# The reference agent is given these *instead of* the whole-PDP get_listing_details, so tool-calling
# is gradable ("did it fetch the field the user actually asked about"). get_listing_details stays in
# the env for callers/tests that want the full record.


def _rec_or_err(db: StaysDB, listing_id: str):
    rec = db.get(listing_id)
    return rec, (
        None if rec is not None else {"error": "unknown_listing", "listing_id": listing_id}
    )


def fetch_location(db: StaysDB, listing_id: str) -> dict:
    """City / region / country of a listing."""
    rec, err = _rec_or_err(db, listing_id)
    if err:
        return err
    loc = rec["listing_details"]["location"]
    return {
        "listing_id": listing_id,
        "city": loc["city"],
        "location_id": loc["location_id"],
        "country_code": loc.get("country_code"),
    }


def fetch_num_guests(db: StaysDB, listing_id: str) -> dict:
    """Maximum guests a listing accommodates."""
    rec, err = _rec_or_err(db, listing_id)
    if err:
        return err
    return {"listing_id": listing_id, "max_guests": rec["listing_details"]["max_guests"]}


def fetch_price(db: StaysDB, listing_id: str) -> dict:
    """Nightly price + currency (flat catalog rule; use quote_reservation for a dated total)."""
    rec, err = _rec_or_err(db, listing_id)
    if err:
        return err
    return {
        "listing_id": listing_id,
        "nightly_price": rec["availability"]["nightly_price"],
        "currency": rec["pricing"].get("currency", "USD"),
    }


def fetch_amenity(db: StaysDB, listing_id: str) -> dict:
    """Amenity list for a listing."""
    rec, err = _rec_or_err(db, listing_id)
    if err:
        return err
    return {"listing_id": listing_id, "amenities": rec["listing_details"]["amenities"]}
