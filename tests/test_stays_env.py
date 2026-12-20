"""Stays env smoke tests: deterministic search/quote, reservation lifecycle, task load + validate.

Builds a tiny synthetic fixture (3 USD listings, 1 task) in tmp — no real data, no network.
Pricing is data-driven: currency only, nightly price in availability, no fee breakdown.
"""

import json

import pytest
from lodge_bench.envs.stays import tools as T
from lodge_bench.envs.stays.db import StaysDB
from lodge_bench.envs.stays.task import load_tasks
from lodge_bench.envs.stays.validate import validate

CI, CO = "2027-06-05", "2027-06-08"


def _listing(lid, region, city, cc, price, guests, rating, amenities):
    return {
        "listing_id": lid,
        "listing_details": {
            "title": f"place in {city}",
            "description": "synthetic fixture",
            "location": {"location_id": region, "city": city, "country_code": cc},
            "property_type": "apartment",
            "room_type": "entire_place",
            "max_guests": guests,
            "bedrooms": 1,
            "bathrooms": 1.0,
            "amenities": amenities,
            "quality": {"rating": rating, "review_count": 10},
        },
        "availability": {"nightly_price": price, "min_nights": 1, "max_nights": None},
        "pricing": {"currency": "USD"},
        "policies": {
            "cancellation_policy_id": "moderate_v1",
            "booking_method": "instant",
            "pets_allowed": False,
        },
        "metadata": {
            "catalog_version": "fixture",
            "schema_version": "1.0.0",
            "generator_version": "fixture",
            "synthetic": True,
        },
    }


@pytest.fixture
def env(tmp_path):
    catalog = [
        _listing(
            "synth_000001",
            "location_001",
            "Lisbon",
            "PT",
            150,
            4,
            4.9,
            ["wifi", "kitchen", "washer"],
        ),
        _listing(
            "synth_000002", "location_001", "Lisbon", "PT", 120, 2, 4.7, ["wifi", "kitchen"]
        ),
        _listing(
            "synth_000003", "location_002", "Barcelona", "ES", 180, 3, 4.8, ["wifi", "kitchen"]
        ),
    ]
    cpath = tmp_path / "catalog.json"
    cpath.write_text(json.dumps(catalog))
    tasks = [
        {
            "task_id": "task_000001",
            "hidden_goal": {
                "instruction": "quiet Lisbon studio for 2, wifi + kitchen, ~150/night",
                "search_scope_type": "nearby",
                "party": {"adults": 2, "children": 0, "pets": 0},
                "dates": {"checkin": CI, "checkout": CO},
                "hard_constraints": ["entire_place", "wifi", "kitchen"],
                "soft_constraints": ["washer"],
            },
            "grounding": {
                "target_listing_id": "synth_000001",
                "distractor_listing_ids": ["synth_000002"],
            },
            "success_criterion": "books an entire place in the Lisbon area with wifi + kitchen",
            "metadata": {"source_goal_id": "g-abc", "date_flexibility": "no_dates"},
        }
    ]
    tpath = tmp_path / "tasks.json"
    tpath.write_text(json.dumps(tasks))
    return cpath, tpath


def test_search_ranking_and_quote(env):
    cpath, _ = env
    db = StaysDB(cpath)
    s = T.search_listings(db, CI, CO, guests=2, city="Lisbon")
    assert [r["listing_id"] for r in s] == ["synth_000001", "synth_000002"]  # rating desc
    q = T.quote_reservation(db, "synth_000001", CI, CO, 2)
    assert q["currency"] == "USD"
    assert q["line_items"] == {"accommodation": 450}  # 150 * 3 nights, no fees
    assert q["total"] == 450


def test_reservation_lifecycle(env):
    cpath, _ = env
    db = StaysDB(cpath)
    r = T.create_reservation(db, "synth_000001", CI, CO, 2)
    assert r["status"] == "confirmed"
    booked_gone = not any(
        x["listing_id"] == "synth_000001"
        for x in T.search_listings(db, CI, CO, guests=2, city="Lisbon")
    )
    assert booked_gone
    assert T.create_reservation(db, "synth_000001", CI, CO, 2).get("error") == "unavailable"
    assert T.create_reservation(db, "synth_000003", CI, CO, 9).get("error") == "over_capacity"
    assert T.cancel_reservation(db, r["reservation_id"])["status"] == "cancelled"
    restored = any(
        x["listing_id"] == "synth_000001"
        for x in T.search_listings(db, CI, CO, guests=2, city="Lisbon")
    )
    assert restored


def test_tasks_load_and_validate(env):
    cpath, tpath = env
    tasks = load_tasks(tpath)
    assert tasks[0].scope_type == "nearby"
    assert tasks[0].target_listing_id == "synth_000001"
    assert validate(cpath, tpath) == []  # valid fixture


def test_validate_catches_missing_target(env, tmp_path):
    cpath, _ = env
    bad = [
        {
            "task_id": "task_bad",
            "hidden_goal": {
                "instruction": "x",
                "search_scope_type": "precise",
                "party": {"adults": 1},
                "dates": {"checkin": CI, "checkout": CO},
            },
            "grounding": {"target_listing_id": "synth_999999", "distractor_listing_ids": []},
        }
    ]
    bpath = tmp_path / "bad_tasks.json"
    bpath.write_text(json.dumps(bad))
    errors = validate(cpath, bpath)
    assert any("not in catalog" in e for e in errors)


def test_fetch_tools(env):
    cpath, _ = env
    db = StaysDB(cpath)
    assert T.fetch_location(db, "synth_000001")["city"] == "Lisbon"
    assert T.fetch_location(db, "synth_000001")["country_code"] == "PT"
    assert T.fetch_num_guests(db, "synth_000001")["max_guests"] == 4
    assert T.fetch_price(db, "synth_000001")["nightly_price"] == 150
    assert set(T.fetch_amenity(db, "synth_000001")["amenities"]) == {"wifi", "kitchen", "washer"}
    assert T.fetch_location(db, "999999").get("error") == "unknown_listing"
