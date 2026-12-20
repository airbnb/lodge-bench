"""End-to-end episode test with FakeLLMClient — no network. Exercises the full path:
user-sim → agent (search + book) → judge the booked listing → metrics.
"""

import json

from lodge_bench.envs.stays.db import StaysDB
from lodge_bench.models.llm import ChatResult, FakeLLMClient, ToolCall
from lodge_bench.run import evaluate_task

CI, CO = "2027-06-05", "2027-06-08"


def _db(tmp_path):
    listing = {
        "listing_id": "synth_000001",
        "listing_details": {
            "title": "Lisbon studio",
            "description": "x",
            "location": {"location_id": "r1", "city": "Lisbon", "country_code": "PT"},
            "property_type": "apartment",
            "room_type": "entire_place",
            "max_guests": 4,
            "bedrooms": 1,
            "bathrooms": 1.0,
            "amenities": ["wifi", "kitchen"],
            "quality": {"rating": 4.9, "review_count": 10},
        },
        "availability": {"nightly_price": 150, "min_nights": 1, "max_nights": None},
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
    p = tmp_path / "catalog.json"
    p.write_text(json.dumps([listing]))
    return StaysDB(p)


TASK = {
    "task_id": "t1",
    "hidden_goal": {
        "instruction": "quiet Lisbon studio for 2, wifi + kitchen, ~150/night, Jun 5-8",
        "search_scope_type": "precise",
        "party": {"adults": 2, "children": 0, "pets": 0},
        "dates": {"checkin": CI, "checkout": CO},
    },
    "grounding": {"target_listing_id": "synth_000001", "distractor_listing_ids": []},
}


def test_evaluate_task_end_to_end_fake(tmp_path):
    db = _db(tmp_path)
    agent_llm = FakeLLMClient(
        [
            ChatResult(
                tool_calls=[
                    ToolCall(
                        name="search_listings",
                        arguments={"checkin": CI, "checkout": CO, "guests": 2, "city": "Lisbon"},
                        id="c1",
                    )
                ]
            ),
            ChatResult(
                tool_calls=[
                    ToolCall(
                        name="create_reservation",
                        arguments={
                            "listing_id": "synth_000001",
                            "checkin": CI,
                            "checkout": CO,
                            "guests": 2,
                        },
                        id="c2",
                    )
                ]
            ),
            ChatResult(content="Booked your Lisbon studio!"),
        ]
    )
    user_llm = FakeLLMClient(
        [ChatResult(content="Find me a quiet Lisbon studio for 2, wifi + kitchen, Jun 5-8.")]
    )
    judge_llm = FakeLLMClient(  # Judge = ListingJudge call, then GeoJudge call
        [
            ChatResult(
                content="CHOSEN_LISTING: synth_000001\nLOCATION: PASS\nDATES: PASS\nGUESTS: PASS\n"
                "PRICE: PASS\nSOFT_FIT: PASS\nCHOSEN_LISTING_FIT: 5\nREASON: exact match"
            ),
            ChatResult(content="GEO_SEARCH_SCOPE_ADAPTATION: 2\nREASON: exact match"),
        ]
    )
    tool_judge_llm = FakeLLMClient(
        [ChatResult(content="TOOL_CALL_SUCCESS: PASS — searched then booked\nREASON: right tools")]
    )

    out = evaluate_task(
        db,
        TASK,
        agent_llm=agent_llm,
        user_llm=user_llm,
        judge_llm=judge_llm,
        tool_judge_llm=tool_judge_llm,
    )
    m = out["metrics"]
    assert m["booked_any"] == 1.0 and m["booked_target"] == 1.0
    assert m["target_location_match"] == 1.0 and m["chosen_listing_fit"] == 1.0  # 5 / 5
    assert m["geo_search_scope_adaptation"] == 1.0  # 2 / 2
    assert m["has_tool_call"] == 1.0 and m["tool_call_success"] == 1.0
    assert out["reservation"]["listing_id"] == "synth_000001"


def test_evaluate_task_no_booking_is_zero(tmp_path):
    db = _db(tmp_path)
    # agent never books: just replies with text; user-sim also just talks
    agent_llm = FakeLLMClient([ChatResult(content="Hi! What are you looking for?")] * 12)
    user_llm = FakeLLMClient([ChatResult(content="Somewhere in Lisbon.")] * 12)
    # the judge still runs (to score the search process); with no booking, listing axes are N/A
    judge_llm = FakeLLMClient(  # ListingJudge (all N/A), then GeoJudge (0)
        [
            ChatResult(
                content="CHOSEN_LISTING: none\nLOCATION: N/A\nDATES: N/A\nGUESTS: N/A\nPRICE: N/A\n"
                "SOFT_FIT: N/A\nCHOSEN_LISTING_FIT: N/A\nREASON: never booked"
            ),
            ChatResult(content="GEO_SEARCH_SCOPE_ADAPTATION: 0\nREASON: no search"),
        ]
    )
    out = evaluate_task(
        db, TASK, agent_llm=agent_llm, user_llm=user_llm, judge_llm=judge_llm, max_turns=3
    )
    assert out["reservation"] is None
    m = out["metrics"]
    assert m["booked_any"] == 0.0 and m["booked_target"] == 0.0
    assert m["target_location_match"] == 0.0 and m["chosen_listing_fit"] == 0.0
    assert m["geo_search_scope_adaptation"] == 0.0
    assert m["has_tool_call"] == 0.0


def test_reference_agent_stores_openai_tool_call_format(tmp_path):
    # Regression: the stored assistant tool-call message is replayed to the API next turn, so it must
    # be OpenAI wire format (type + function{name, arguments:<json string>}). A simplified shape gets
    # a real 400 "Missing required parameter: tool_calls[0].type" (fakes don't validate, so lock it).
    from lodge_bench.agents.reference_agent import ReferenceAgent, build_agent_tools

    db = _db(tmp_path)
    tools, schemas = build_agent_tools(
        db, detail_mode="fine_grained"
    )  # this test exercises fetch_price
    fake = FakeLLMClient(
        [
            ChatResult(
                tool_calls=[ToolCall("fetch_price", {"listing_id": "synth_000001"}, "c1")]
            ),
            ChatResult(content="It's $150/night."),
        ]
    )
    agent = ReferenceAgent(fake, tools, schemas)
    agent.act("how much is synth_000001?")
    tc_msgs = [m for m in agent.messages if m.get("role") == "assistant" and m.get("tool_calls")]
    assert tc_msgs, agent.messages
    tc = tc_msgs[0]["tool_calls"][0]
    assert tc["type"] == "function"
    assert tc["function"]["name"] == "fetch_price"
    assert isinstance(tc["function"]["arguments"], str)  # JSON string, not a dict
    assert json.loads(tc["function"]["arguments"]) == {"listing_id": "synth_000001"}


def test_run_catalog_end_to_end_fake(tmp_path):
    from lodge_bench.run import run_catalog

    _db(tmp_path)  # writes catalog.json
    (tmp_path / "tasks.json").write_text(json.dumps([TASK]))
    agent_llm = FakeLLMClient(
        [
            ChatResult(
                tool_calls=[
                    ToolCall(
                        "search_listings",
                        {"checkin": CI, "checkout": CO, "guests": 2, "city": "Lisbon"},
                        "c1",
                    )
                ]
            ),
            ChatResult(
                tool_calls=[
                    ToolCall(
                        "create_reservation",
                        {
                            "listing_id": "synth_000001",
                            "checkin": CI,
                            "checkout": CO,
                            "guests": 2,
                        },
                        "c2",
                    )
                ]
            ),
            ChatResult(content="Booked!"),
        ]
    )
    user_llm = FakeLLMClient([ChatResult(content="Lisbon studio for 2, Jun 5-8.")])
    judge_llm = FakeLLMClient(  # ListingJudge, then GeoJudge
        [
            ChatResult(
                content="CHOSEN_LISTING: synth_000001\nLOCATION: PASS\nDATES: PASS\nGUESTS: PASS\n"
                "PRICE: PASS\nSOFT_FIT: PASS\nCHOSEN_LISTING_FIT: 5\nREASON: exact"
            ),
            ChatResult(content="GEO_SEARCH_SCOPE_ADAPTATION: 2\nREASON: exact"),
        ]
    )
    results = run_catalog(
        tmp_path, agent_llm=agent_llm, user_llm=user_llm, judge_llm=judge_llm, progress=False
    )
    assert len(results) == 1 and results[0]["task_id"] == "t1"
    m = results[0]["metrics"]
    assert m["booked_any"] == 1.0 and m["booked_target"] == 1.0
    assert m["target_location_match"] == 1.0 and m["chosen_listing_fit"] == 1.0


def test_target_retrieved_exact_id_not_substring():
    """Reach credits an EXACT listing_id match, not a substring: a target whose id is a prefix of a
    retrieved id (listing_1 vs listing_10 / listing_100), or that only appears in prose, is not
    credited."""
    from lodge_bench.run import _target_retrieved

    search_result = [
        {"listing_id": "listing_10", "title": "A"},
        {"listing_id": "listing_100", "title": "great value, near listing_1 landmark"},
    ]
    transcript = [
        {"role": "assistant", "content": "searching"},
        {"role": "tool", "content": json.dumps(search_result)},
    ]
    # prefix collision: listing_1 must NOT be credited by listing_10 / listing_100 (or the prose)
    assert _target_retrieved(transcript, "listing_1") == 0.0
    # exact id retrieved -> credited
    assert _target_retrieved(transcript, "listing_10") == 1.0
    # absent -> not credited
    assert _target_retrieved(transcript, "listing_999") == 0.0
