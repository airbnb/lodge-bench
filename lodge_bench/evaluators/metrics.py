"""LODGE-Bench success metrics — deterministic derivation from the episode reservation + the judge.

Single source for the leaderboard metrics, defined for the frozen-environment benchmark. ``booked_any`` / ``booked_target`` are mechanical from the env reservation
(booking is a real tool, ``create_reservation``). The listing-fit axes are judged against the CHOSEN
listing the Judge identifies from the transcript (the reserved listing, or the one the guest
selected without a formal booking), so an episode that converged on a good listing still contributes
fit signal; only when the judge finds no chosen listing are they N/A -> 0. The process metric
``geo_search_scope_adaptation`` is scored from the agent's search behavior even when nothing was chosen.

Two families:
- mechanical (read the final reservation state vs the task, no LLM): ``booked_any``, ``booked_target``,
  plus the diagnostics ``booked_target_listing`` / ``booking_dates_match`` / ``booking_party_match``.
  Only reservations still ``confirmed`` at the end of the episode count; a booking the agent cancelled
  is not an outcome. ``booked_target`` requires exactly one live reservation, on the target listing,
  for the goal's stay (check-in month/day and nights or check-out month/day; the year is ignored
  because the guest never states one) and party (adults + children). Several live reservations score
  ``booked_any`` but no ``booked_target*``: they are not one traveler's booking.
- judge-derived (scored on the chosen listing): per-axis ``target_location_match`` / ``price_fit`` /
  ``soft_preference_fit`` / ``date_fit`` / ``guest_fit`` (PASS = 1, everything else = 0), the graded
  ``chosen_listing_fit`` (raw 1-5 / 5; N/A = 0), and the graded ``geo_search_scope_adaptation`` (raw 0-2 / 2).

``booked_any``, ``booked_target``, ``target_location_match``, ``chosen_listing_fit`` are the main
outcome metrics; ``geo_search_scope_adaptation`` is the process metric. ``price_fit`` /
``soft_preference_fit`` / ``date_fit`` / ``guest_fit`` are per-axis diagnostics.
"""

from __future__ import annotations

from datetime import date

METRICS = (
    "booked_any",
    "booked_target",
    "booked_target_listing",
    "booking_dates_match",
    "booking_party_match",
    "target_location_match",
    "price_fit",
    "soft_preference_fit",
    "chosen_listing_fit",
    "geo_search_scope_adaptation",
    "date_fit",
    "guest_fit",
)


def _pass(v) -> float:
    """A judge axis -> 1.0 if PASS else 0.0. FAIL, N/A, and a missing axis all count as 0.0."""
    return 1.0 if str(v).strip().upper() == "PASS" else 0.0


def _graded(v, hi: int) -> float:
    """A raw graded score in [0, hi] normalized to [0, 1]; None / non-numeric -> 0.0."""
    return float(v) / hi if isinstance(v, (int, float)) else 0.0


def live_reservations(reservations) -> list[dict]:
    """The reservations still ``confirmed`` (insertion order), from a dict or list of records."""
    recs = reservations.values() if isinstance(reservations, dict) else (reservations or [])
    return [r for r in recs if r.get("status") == "confirmed"]


def _guest_count(value) -> int | None:
    """``guests`` as an int, or None when it is not a whole number (bools, 2.5 and "two" are not)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip()
        return int(value) if value.isdigit() else None
    if isinstance(value, (int, float)) and float(value).is_integer():
        return int(value)
    return None


def _has_leap_day(checkin: date, checkout: date) -> bool:
    """Whether the stay includes a night that begins on 29 February."""
    for year in range(checkin.year, checkout.year + 1):
        try:
            if checkin <= date(year, 2, 29) < checkout:
                return True
        except ValueError:
            continue
    return False


def stay_matches(reservation: dict, goal: dict) -> dict:
    """Whether a reservation is for the goal's stay and party.

    Dates match on check-in month/day plus the number of nights, ignoring the year: the guest never
    states a year and the agent resolves dates to their next occurrence, so the year depends on when the
    run happens. A stay across 29 February also matches on its check-out month/day when the nights differ
    by exactly that leap day (a booked year whose leap-ness differs from the goal's).
    Party matches when ``guests`` == adults + children (pets are not a reservation field). A record
    with missing or malformed dates matches nothing, rather than raising.
    """
    party = goal.get("party", {})
    want_guests = party.get("adults", 1) + party.get("children", 0)
    try:
        ci = date.fromisoformat(reservation["checkin"])
        co = date.fromisoformat(reservation["checkout"])
        gci = date.fromisoformat(goal["dates"]["checkin"])
        gco = date.fromisoformat(goal["dates"]["checkout"])
        nights, goal_nights = (co - ci).days, (gco - gci).days
        dates_match = (ci.month, ci.day) == (gci.month, gci.day) and (
            nights == goal_nights
            or (
                # Same check-out date: only when a leap day explains the one-night difference.
                (co.month, co.day) == (gco.month, gco.day)
                and abs(nights - goal_nights) == 1
                and _has_leap_day(ci, co) != _has_leap_day(gci, gco)
            )
        )
    except (KeyError, TypeError, ValueError):
        dates_match = False
    return {
        "dates_match": dates_match,
        "party_match": _guest_count(reservation.get("guests", 1)) == want_guests,
    }


def task_metrics(*, reservations, target_listing_id: str, goal: dict, judgment: dict) -> dict:
    """The per-task metrics in ``[0, 1]``.

    reservations: the episode's reservation records (dict or list); only ``confirmed`` ones count.
    target_listing_id: the target listing.
    goal: the task's ``hidden_goal`` (``dates`` + ``party``), for the stay/party check.
    judgment: the parsed ``Judge`` output — per-axis ``location`` / ``dates`` / ``guests`` /
        ``price`` / ``soft_fit`` (PASS/FAIL/N/A), and the graded ``chosen_listing_fit`` (1-5) and
        ``geo_search_scope_adaptation`` (0-2). When there is no booking the listing axes are N/A (-> 0),
        but ``geo_search_scope_adaptation`` is still scored from the agent's search behavior.
    """
    j = judgment or {}
    live = live_reservations(reservations)
    # Exactly one live booking is scored; several at once is not one traveler's booking.
    scored = live[0] if len(live) == 1 else None
    on_target = scored is not None and str(scored["listing_id"]) == str(target_listing_id)
    match = stay_matches(scored, goal) if scored else {"dates_match": False, "party_match": False}
    return {
        # mechanical
        "booked_any": 1.0 if live else 0.0,
        "booked_target": 1.0
        if (on_target and match["dates_match"] and match["party_match"])
        else 0.0,
        "booked_target_listing": 1.0 if on_target else 0.0,
        "booking_dates_match": 1.0 if match["dates_match"] else 0.0,
        "booking_party_match": 1.0 if match["party_match"] else 0.0,
        # per-axis (PASS = 1; N/A / no booking -> 0)
        "target_location_match": _pass(j.get("location")),
        "price_fit": _pass(j.get("price")),
        "soft_preference_fit": _pass(j.get("soft_fit")),
        "date_fit": _pass(j.get("dates")),
        "guest_fit": _pass(j.get("guests")),
        # graded, normalized to [0, 1]
        "chosen_listing_fit": _graded(j.get("chosen_listing_fit"), 5),
        "geo_search_scope_adaptation": _graded(j.get("geo_search_scope_adaptation"), 2),
    }
