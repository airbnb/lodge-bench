"""Booking-outcome scoring: only the final LIVE reservation counts, and ``booked_target`` requires the
goal's stay and party, not just the target listing id. Offline (FakeLLMClient), no network.
"""

import json
from pathlib import Path

import pytest
from lodge_bench.envs.stays import tools as T
from lodge_bench.envs.stays.db import StaysDB
from lodge_bench.evaluators.metrics import stay_matches, task_metrics
from lodge_bench.models.llm import ChatResult, FakeLLMClient, ToolCall
from lodge_bench.run import evaluate_task, rescore_result, reservations_from_transcript

CI, CO = "2027-06-05", "2027-06-08"
TARGET, OTHER = "synth_000001", "synth_000002"
GOAL = {
    "instruction": "Lisbon studio for 2, Jun 5-8",
    "search_scope_type": "precise",
    "party": {"adults": 2, "children": 0, "pets": 0},
    "dates": {"checkin": CI, "checkout": CO},
}
TASK = {
    "task_id": "t1",
    "hidden_goal": GOAL,
    "grounding": {"target_listing_id": TARGET, "distractor_listing_ids": [OTHER]},
}
JUDGE = [
    ChatResult(content="CHOSEN_LISTING: none\nCHOSEN_LISTING_FIT: N/A\nREASON: x"),
    ChatResult(content="GEO_SEARCH_SCOPE_ADAPTATION: 2\nREASON: x"),
]
USER = ChatResult(content="<label>SEARCH</label><content>Lisbon studio for 2, Jun 5-8</content>")


def _listing(lid):
    return {
        "listing_id": lid,
        "listing_details": {
            "title": f"Lisbon studio {lid}",
            "description": "x",
            "location": {"location_id": "r1", "city": "Lisbon", "country_code": "PT"},
            "property_type": "apartment",
            "room_type": "entire_place",
            "max_guests": 4,
            "bedrooms": 1,
            "bathrooms": 1.0,
            "amenities": ["wifi"],
            "quality": {"rating": None, "review_count": 0},
        },
        "availability": {"nightly_price": 150, "min_nights": 1, "max_nights": None},
        "pricing": {"currency": "USD"},
        "policies": {
            "cancellation_policy_id": "moderate",
            "booking_method": "instant",
            "pets_allowed": False,
        },
        "metadata": {"synthetic": True},
    }


@pytest.fixture
def db(tmp_path):
    p = tmp_path / "catalog.json"
    p.write_text(json.dumps([_listing(TARGET), _listing(OTHER)]))
    return StaysDB(p)


def _book(lid, cid, checkin=CI, checkout=CO, guests=2):
    args = {"listing_id": lid, "checkin": checkin, "checkout": checkout}
    if guests is not None:
        args["guests"] = guests
    return ChatResult(tool_calls=[ToolCall("create_reservation", args, cid)])


def _cancel(rid, cid):
    return ChatResult(tool_calls=[ToolCall("cancel_reservation", {"reservation_id": rid}, cid)])


def _run(db, agent_script, max_turns=3, user_turns=3):
    return evaluate_task(
        db,
        TASK,
        agent_llm=FakeLLMClient(agent_script),
        user_llm=FakeLLMClient([USER] * user_turns),
        judge_llm=FakeLLMClient(list(JUDGE)),
        vagueness_level="L1",
        max_turns=max_turns,
    )


def _res(lid=TARGET, checkin=CI, checkout=CO, guests=2, status="confirmed", rid="r1"):
    return {
        "reservation_id": rid,
        "listing_id": lid,
        "checkin": checkin,
        "checkout": checkout,
        "guests": guests,
        "status": status,
    }


def _m(reservations):
    return task_metrics(reservations=reservations, target_listing_id=TARGET, goal=GOAL, judgment={})


# --- Bug 1: the scored booking is the final live one, not the first ever made ---


def test_target_cancelled_then_other_booked_scores_other(db):
    out = _run(
        db,
        [
            _book(TARGET, "a"),
            _cancel("reservation_000001", "b"),
            _book(OTHER, "c"),
            ChatResult(content="Booked!"),
        ],
    )
    assert out["outcome"] == "booked" and out["reservation"]["listing_id"] == OTHER
    assert out["metrics"]["booked_any"] == 1.0 and out["metrics"]["booked_target"] == 0.0


def test_other_cancelled_then_target_booked_scores_target(db):
    out = _run(
        db,
        [
            _book(OTHER, "a"),
            _cancel("reservation_000001", "b"),
            _book(TARGET, "c"),
            ChatResult(content="Booked!"),
        ],
    )
    assert out["reservation"]["listing_id"] == TARGET
    assert out["metrics"]["booked_target"] == 1.0


def test_book_and_cancel_in_one_turn_does_not_end_the_episode(db):
    out = _run(
        db,
        [
            _book(OTHER, "a"),
            _cancel("reservation_000001", "b"),
            ChatResult(content="Cancelled that one. Anything else?"),
            _book(TARGET, "c"),
            ChatResult(content="Booked!"),
        ],
    )
    assert out["outcome"] == "booked" and out["reservation"]["listing_id"] == TARGET
    assert out["metrics"]["booked_target"] == 1.0


def test_book_and_cancel_only_is_no_booking(db):
    out = _run(
        db,
        [_book(TARGET, "a"), _cancel("reservation_000001", "b"), ChatResult(content="Done.")],
        max_turns=1,
    )
    assert out["reservation"] is None and out["outcome"] == "max_turns"
    assert out["metrics"]["booked_any"] == 0.0 and out["metrics"]["booked_target"] == 0.0


def test_several_live_bookings_do_not_score_the_target(db):
    out = _run(db, [_book(OTHER, "a"), _book(TARGET, "b"), ChatResult(content="Booked both!")])
    assert out["outcome"] == "multiple_bookings" and out["reservation"] is None
    assert out["metrics"]["booked_any"] == 1.0
    assert out["metrics"]["booked_target"] == 0.0 and out["metrics"]["booked_target_listing"] == 0.0


# --- Bug 2: booked_target requires the goal's stay and party ---


def test_exact_booking_is_target():
    m = _m([_res()])
    assert m["booked_target"] == m["booked_target_listing"] == 1.0
    assert m["booking_dates_match"] == m["booking_party_match"] == 1.0


@pytest.mark.parametrize(
    "res, field",
    [
        (_res(checkin="2027-12-01", checkout="2027-12-04"), "booking_dates_match"),  # wrong dates
        (_res(checkout="2027-06-10"), "booking_dates_match"),  # right check-in, longer stay
        (_res(guests=1), "booking_party_match"),  # party of 2 booked for 1
        (_res(guests=4), "booking_party_match"),
    ],
)
def test_target_listing_with_wrong_stay_is_not_target(res, field):
    m = _m([res])
    assert m["booked_target_listing"] == 1.0 and m["booked_target"] == 0.0
    assert m[field] == 0.0


def test_stay_match_ignores_the_year():
    # The guest never states a year; an agent run after June 2027 books the next occurrence.
    assert stay_matches(_res(checkin="2028-06-05", checkout="2028-06-08"), GOAL) == {
        "dates_match": True,
        "party_match": True,
    }


def test_party_counts_children():
    goal = {**GOAL, "party": {"adults": 2, "children": 1, "pets": 1}}
    assert stay_matches(_res(guests=3), goal)["party_match"]
    assert not stay_matches(_res(guests=2), goal)["party_match"]


def test_omitted_guests_defaults_to_one_and_fails_party(db):
    out = _run(db, [_book(TARGET, "a", guests=None), ChatResult(content="Booked!")])
    assert out["reservation"]["guests"] == 1
    assert out["metrics"]["booked_target_listing"] == 1.0 and out["metrics"]["booked_target"] == 0.0


def test_cancelled_reservation_scores_nothing():
    m = _m([_res(status="cancelled")])
    assert m["booked_any"] == m["booked_target"] == m["booked_target_listing"] == 0.0


# --- Offline rescoring of stored episodes ---


def test_rescore_from_transcript_matches_live_scoring(db):
    out = _run(
        db,
        [
            _book(TARGET, "a"),
            _cancel("reservation_000001", "b"),
            _book(OTHER, "c"),
            ChatResult(content="Booked!"),
        ],
    )
    recs = reservations_from_transcript(out["transcript"])
    assert [(r["listing_id"], r["status"]) for r in recs] == [
        (TARGET, "cancelled"),
        (OTHER, "confirmed"),
    ]
    assert rescore_result(TASK, out) == out["metrics"]


def test_strict_target_is_reachable_for_every_release_task():
    """Booking each target for the goal's own stay and party scores booked_target = 1 on the whole
    frozen release, so the strict definition never makes a task unsolvable."""
    d = Path(__file__).resolve().parent.parent / "data" / "releases" / "stays_v1"
    db = StaysDB(d / "catalog.json")
    for t in json.loads((d / "tasks.json").read_text()):
        g = t["hidden_goal"]
        party = g["party"]["adults"] + g["party"]["children"]
        db.reservations.clear()
        db._blocked.clear()
        res = T.create_reservation(
            db,
            t["grounding"]["target_listing_id"],
            g["dates"]["checkin"],
            g["dates"]["checkout"],
            party,
        )
        assert "error" not in res, (t["task_id"], res)
        m = task_metrics(
            reservations=[res],
            target_listing_id=t["grounding"]["target_listing_id"],
            goal=g,
            judgment={},
        )
        assert m["booked_target"] == 1.0, t["task_id"]


def test_fractional_guests_do_not_match_the_party():
    # The env accepts a non-integer guest count; it must not be truncated into a match.
    assert not stay_matches(_res(guests=2.5), GOAL)["party_match"]
    assert stay_matches(_res(guests=2.0), GOAL)["party_match"]


def test_replay_does_not_need_the_tool_message_name():
    # OpenAI wire format only requires tool_call_id on a tool message; other harnesses omit `name`.
    transcript = [
        {"role": "tool", "tool_call_id": "a", "content": json.dumps(_res(rid="r1"))},
        {
            "role": "tool",
            "tool_call_id": "b",
            "content": json.dumps(_res(rid="r1", status="cancelled")),
        },
        {
            "role": "tool",
            "tool_call_id": "c",
            "content": json.dumps({"error": "unknown_reservation", "reservation_id": "r9"}),
        },
    ]
    assert [r["status"] for r in reservations_from_transcript(transcript)] == ["cancelled"]


def test_rescore_refuses_a_transcript_it_cannot_read():
    stored = {
        "transcript": [{"role": "user", "content": "hi"}],
        "reservation": _res(),
        "judged": {},
    }
    with pytest.raises(ValueError):
        rescore_result(TASK, stored)


# --- Follow-up review fixes ---


def test_rescore_refuses_an_unreadable_multiple_bookings_run():
    # Several live bookings leave `reservation` None; the guard must key on the outcome too, or the
    # run would silently re-score as "no booking".
    stored = {
        "transcript": [{"role": "user", "content": "hi"}],
        "reservation": None,
        "outcome": "multiple_bookings",
        "judged": {},
    }
    with pytest.raises(ValueError):
        rescore_result(TASK, stored)


def test_rescore_accepts_a_run_that_never_booked():
    stored = {
        "transcript": [{"role": "user", "content": "hi"}],
        "reservation": None,
        "outcome": "max_turns",
        "judged": {},
    }
    assert rescore_result(TASK, stored)["booked_any"] == 0.0


def test_several_live_bookings_rescore_to_the_live_run(db):
    out = _run(db, [_book(OTHER, "a"), _book(TARGET, "b"), ChatResult(content="Booked both!")])
    assert out["outcome"] == "multiple_bookings"
    assert rescore_result(TASK, out) == out["metrics"]


def test_every_reservation_made_is_persisted_with_the_result(db):
    out = _run(
        db,
        [
            _book(TARGET, "a"),
            _cancel("reservation_000001", "b"),
            _book(OTHER, "c"),
            ChatResult(content="Booked!"),
        ],
    )
    assert [(r["listing_id"], r["status"]) for r in out["reservations"]] == [
        (TARGET, "cancelled"),
        (OTHER, "confirmed"),
    ]


def test_leap_year_stay_matches_on_either_nights_or_checkout_date():
    goal = {**GOAL, "dates": {"checkin": "2027-02-27", "checkout": "2027-03-02"}}  # 3 nights
    # Same nights, next year (leap): check-out lands on 1 March.
    assert stay_matches(_res(checkin="2028-02-27", checkout="2028-03-01"), goal)["dates_match"]
    # Same check-out date, next year (leap): one more night.
    assert stay_matches(_res(checkin="2028-02-27", checkout="2028-03-02"), goal)["dates_match"]
    assert not stay_matches(_res(checkin="2028-02-27", checkout="2028-03-05"), goal)["dates_match"]


def test_same_checkout_date_does_not_excuse_a_different_duration():
    # Check-out month/day equal, but 369 nights: no leap day explains it.
    assert not stay_matches(
        _res(checkin="2027-06-15", checkout="2028-06-18"),
        {**GOAL, "dates": {"checkin": "2027-06-15", "checkout": "2027-06-18"}},
    )["dates_match"]
    # One night longer without a leap day in either stay is not a match either.
    assert not stay_matches(
        _res(checkin="2027-06-15", checkout="2027-06-19"),
        {**GOAL, "dates": {"checkin": "2027-06-15", "checkout": "2027-06-18"}},
    )["dates_match"]


@pytest.mark.parametrize(
    "res",
    [
        _res(checkin="June 5", checkout="June 8"),
        _res(checkin=None, checkout=None),
        {"listing_id": TARGET, "status": "confirmed", "guests": 2},
    ],
)
def test_malformed_reservation_dates_do_not_match_or_raise(res):
    assert stay_matches(res, GOAL) == {"dates_match": False, "party_match": True}


@pytest.mark.parametrize(
    "guests, ok", [(2, True), (2.0, True), ("2", True), (True, False), (2.5, False), ("two", False)]
)
def test_guest_count_is_coerced_without_accepting_bools(guests, ok):
    assert stay_matches(_res(guests=guests), GOAL)["party_match"] is ok


# --- Termination controls ---


def _guest(label, text="ok"):
    return ChatResult(content=f"<label>{label}</label><content>{text}</content>")


def _episode(db, agent_script, user_script, **kw):
    from lodge_bench.evaluators.simulator import run_episode

    return run_episode(
        db,
        "Lisbon studio",
        agent_llm=FakeLLMClient(agent_script),
        user_llm=FakeLLMClient(user_script),
        vagueness_level="L1",
        **kw,
    )


def test_book_without_a_reservation_ends_the_episode_by_default(db):
    out = _episode(
        db,
        [ChatResult(content="Shall I book it?"), _book(TARGET, "a"), ChatResult(content="Done")],
        [_guest("BOOK", "Yes please book it"), _guest("BOOK", "Please go ahead")],
    )
    assert out["outcome"] == "user_book" and out["reservations"] == []


def test_book_grace_turn_lets_the_agent_reserve_after_the_guest_says_book(db):
    out = _episode(
        db,
        [ChatResult(content="Shall I book it?"), _book(TARGET, "a"), ChatResult(content="Done")],
        [_guest("BOOK", "Yes please book it"), _guest("BOOK", "Please go ahead")],
        book_grace_turns=1,
    )
    assert out["outcome"] == "booked" and out["reservation"]["listing_id"] == TARGET


def test_stall_turns_controls_how_many_unproductive_turns_end_the_episode(db):
    agent = [ChatResult(content="hmm")] * 6
    chat = [_guest("CHITCHAT")] * 6
    assert _episode(db, agent, chat)["outcome"] == "stall"
    out = _episode(db, agent, chat, stall_turns=5, max_turns=4)
    assert out["outcome"] == "max_turns" and len(out["user_intents"]) == 4


# --- Geography controls: gazetteer tool, single-shot episodes, locality recall ---

GAZ = {
    "localities": {
        "Lisbon|PT": {
            "city": "Lisbon",
            "cc": "PT",
            "lat": 38.72,
            "lon": -9.14,
            "admin": "Lisboa",
            "listings": 2,
        },
        "Sintra|PT": {
            "city": "Sintra",
            "cc": "PT",
            "lat": 38.80,
            "lon": -9.38,
            "admin": "Lisboa",
            "listings": 1,
        },
        "Porto|PT": {
            "city": "Porto",
            "cc": "PT",
            "lat": 41.15,
            "lon": -8.61,
            "admin": "Porto",
            "listings": 1,
        },
    },
    "anchors": {
        "Cascais|PT": {"city": "Cascais", "cc": "PT", "lat": 38.70, "lon": -9.42, "admin": "Lisboa"}
    },
}


@pytest.fixture
def gaz_db(tmp_path):
    d = tmp_path / "with_gazetteer"
    d.mkdir()
    (d / "catalog.json").write_text(json.dumps([_listing(TARGET), _listing(OTHER)]))
    (d / "gazetteer.json").write_text(json.dumps(GAZ))
    return StaysDB(d / "catalog.json")


def test_find_places_lists_a_regions_localities_and_a_towns_neighbours(gaz_db):
    region = gaz_db.gazetteer.find_places("Lisboa region")
    assert region["type"] == "region" and {x["city"] for x in region["localities"]} == {
        "Lisbon",
        "Sintra",
    }
    near = gaz_db.gazetteer.find_places("Cascais")
    assert near["type"] == "locality"
    assert [x["city"] for x in near["localities"]] == [
        "Sintra",
        "Lisbon",
    ]  # nearest first, Porto too far
    assert gaz_db.gazetteer.find_places("Atlantis")["error"] == "unknown_place"
    # a trailing country is tolerated, and the first recognised part wins
    assert gaz_db.gazetteer.find_places("Lisboa Region, Portugal")["type"] == "region"
    assert gaz_db.gazetteer.find_places("Cascais, Portugal")["type"] == "locality"


def test_gazetteer_tool_is_offered_only_on_request(gaz_db, db):
    from lodge_bench.agents.reference_agent import build_agent_tools, build_system_prompt

    _, schemas = build_agent_tools(gaz_db)
    assert "find_places" not in [s["function"]["name"] for s in schemas]
    tools, schemas = build_agent_tools(gaz_db, extra_tools=("gazetteer",))
    assert "find_places" in [s["function"]["name"] for s in schemas]
    assert tools["find_places"](place="Cascais")["type"] == "locality"
    assert "find_places" in build_system_prompt("full", ("gazetteer",))
    assert "find_places" not in build_system_prompt("full")
    with pytest.raises(ValueError):
        build_agent_tools(db, extra_tools=("gazetteer",))  # catalog without a gazetteer


def test_single_shot_books_without_a_simulator(db):
    from lodge_bench.evaluators.simulator import run_single_shot

    out = run_single_shot(
        db,
        "Lisbon studio for 2, Jun 5-8",
        agent_llm=FakeLLMClient(
            [ChatResult(content="Which one?"), _book(TARGET, "a"), ChatResult(content="Done")]
        ),
    )
    assert out["outcome"] == "booked" and out["reservation"]["listing_id"] == TARGET
    assert (
        out["transcript"][-1]["content"] == "Done"
        and "book it for me" in out["transcript"][1]["content"]
    )


def test_single_shot_reports_no_booking_after_the_nudges(db):
    from lodge_bench.evaluators.simulator import run_single_shot

    out = run_single_shot(db, "x", agent_llm=FakeLLMClient([ChatResult(content="hm")] * 3))
    assert out["outcome"] == "no_booking" and out["reservations"] == []


def test_recall_mode_records_the_model_list_and_skips_the_judge(db):
    out = evaluate_task(
        db,
        TASK,
        agent_llm=FakeLLMClient([ChatResult(content="Lisbon, PT\nSintra, PT")]),
        user_llm=FakeLLMClient([]),
        judge_llm=FakeLLMClient([]),  # an empty script raises if the judge were called
        episode_mode="recall",
    )
    assert (
        out["outcome"] == "recall" and out["transcript"][-1]["content"] == "Lisbon, PT\nSintra, PT"
    )
    assert out["metrics"]["booked_any"] == 0.0


def test_unknown_episode_mode_is_rejected(db):
    with pytest.raises(ValueError):
        evaluate_task(
            db,
            TASK,
            agent_llm=FakeLLMClient([]),
            user_llm=FakeLLMClient([]),
            judge_llm=FakeLLMClient([]),
            episode_mode="oracle",
        )
