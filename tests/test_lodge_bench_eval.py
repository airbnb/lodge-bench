"""Unit tests for the LODGE-Bench eval foundation — pure, no network."""

import json

from lodge_bench.evaluators.judge import Judge, parse_judge_output
from lodge_bench.evaluators.metrics import task_metrics
from lodge_bench.evaluators.tool_judge import (
    ToolCallJudge,
    parse_tool_judge_output,
    render_tool_transcript,
)
from lodge_bench.evaluators.tool_metrics import has_tool_call
from lodge_bench.models.llm import ChatResult, FakeLLMClient, LLMClient

GOAL = {"dates": {"checkin": "2027-06-05", "checkout": "2027-06-08"}, "party": {"adults": 2}}


def _booked(listing_id):
    """One live reservation on ``listing_id`` for GOAL's stay and party."""
    return [
        {
            "reservation_id": "reservation_000001",
            "listing_id": listing_id,
            "checkin": "2027-06-05",
            "checkout": "2027-06-08",
            "guests": 2,
            "status": "confirmed",
        }
    ]


def test_task_metrics_unbooked_listing_axes_zero():
    # No booking: listing axes are 0, but the search process is still scored from the judgment.
    m = task_metrics(
        reservations=[],
        target_listing_id="listing_1",
        goal=GOAL,
        judgment={"geo_search_scope_adaptation": 2},
    )
    assert m["booked_any"] == 0.0 and m["booked_target"] == 0.0
    assert m["target_location_match"] == 0.0 and m["chosen_listing_fit"] == 0.0
    assert m["geo_search_scope_adaptation"] == 1.0  # 2 / 2, judged despite no booking


def test_task_metrics_booked_target():
    m = task_metrics(
        reservations=_booked("listing_1"),
        target_listing_id="listing_1",
        goal=GOAL,
        judgment={
            "location": "PASS",
            "dates": "PASS",
            "guests": "PASS",
            "price": "FAIL",
            "soft_fit": "PASS",
            "chosen_listing_fit": 5,
            "geo_search_scope_adaptation": 2,
        },
    )
    assert m["booked_any"] == 1.0 and m["booked_target"] == 1.0
    assert m["target_location_match"] == 1.0 and m["price_fit"] == 0.0
    assert m["chosen_listing_fit"] == 1.0  # 5 / 5


def test_task_metrics_booked_offtarget_far():
    # far: booked an in-region but non-target listing, not in the exact realized locale
    m = task_metrics(
        reservations=_booked("listing_9"),
        target_listing_id="listing_1",
        goal=GOAL,
        judgment={
            "location": "FAIL",
            "dates": "PASS",
            "guests": "PASS",
            "price": "PASS",
            "soft_fit": "PASS",
            "chosen_listing_fit": 3,
            "geo_search_scope_adaptation": 1,
        },
    )
    assert m["booked_any"] == 1.0 and m["booked_target"] == 0.0
    assert m["target_location_match"] == 0.0
    assert m["chosen_listing_fit"] == 0.6  # 3 / 5
    assert m["geo_search_scope_adaptation"] == 0.5  # 1 / 2


def test_has_tool_call():
    assert has_tool_call([{"role": "assistant", "content": "hi"}]) == 0.0
    assert has_tool_call([{"role": "assistant", "tool_calls": [{"name": "search"}]}]) == 1.0


def test_fake_llm_client_satisfies_protocol():
    c = FakeLLMClient([ChatResult(content="ok")])
    assert isinstance(c, LLMClient)
    assert c.chat([{"role": "user", "content": "x"}]).content == "ok"
    assert c.calls[0]["messages"][0]["content"] == "x"


def test_select_tasks_per_scope_and_limit():
    from collections import Counter

    from lodge_bench.run import select_tasks

    tasks = [
        {"task_id": f"{sc}{i}", "hidden_goal": {"search_scope_type": sc}}
        for sc in ("precise", "nearby", "far")
        for i in range(5)
    ]
    sel = select_tasks(tasks, per_scope={"precise": 2, "far": 10}, seed=0)
    c = Counter(t["hidden_goal"]["search_scope_type"] for t in sel)
    assert c["precise"] == 2  # capped
    assert c["far"] == 5  # only 5 available (min with count)
    assert c.get("nearby", 0) == 0  # not requested
    assert len(select_tasks(tasks, limit=3)) == 3
    assert len(select_tasks(tasks)) == len(tasks)  # no sampler -> all


def test_openai_complete_parses_content_and_tool_calls():
    from types import SimpleNamespace as NS

    from lodge_bench.models.openai_client import OpenAIClient, complete

    class _Stub:  # mimics an openai client's chat.completions.create response shape
        def __init__(self, message):
            self._message = message
            self.chat = NS(completions=NS(create=self._create))

        def _create(self, **kw):
            self.kw = kw
            return NS(choices=[NS(message=self._message)])

    text = _Stub(NS(content="hi", tool_calls=None))
    r = complete(text, "m", [{"role": "user", "content": "x"}])
    assert r.content == "hi" and r.tool_calls == []

    tc = NS(id="c1", function=NS(name="search_listings", arguments='{"city": "Paris"}'))
    calls = _Stub(NS(content=None, tool_calls=[tc]))
    r2 = complete(calls, "m", [], tools=[{"type": "function"}])
    assert r2.tool_calls[0].name == "search_listings"
    assert r2.tool_calls[0].arguments == {"city": "Paris"}
    assert calls.kw["tool_choice"] == "auto"  # passing tools sets tool_choice

    # OpenAIClient wraps a provided client (no network / openai package needed here)
    c = OpenAIClient(model="m", client=_Stub(NS(content="ok", tool_calls=None)))
    assert c.chat([{"role": "user", "content": "x"}]).content == "ok"


def test_render_tool_transcript_keeps_guest_and_calls():
    transcript = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "how much per night?"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "fetch_price", "arguments": '{"listing_id": "l1"}'},
                }
            ],
        },
        {"role": "tool", "name": "fetch_price", "content": "{}"},
        {"role": "assistant", "content": "It's $150."},
    ]
    rendered = render_tool_transcript(transcript)
    assert "GUEST: how much per night?" in rendered
    assert "fetch_price" in rendered and "sys" not in rendered


def test_parse_tool_judge_output():
    assert (
        parse_tool_judge_output("TOOL_CALL_SUCCESS: PASS — good\nREASON: called fetch_price")[
            "tool_call_success"
        ]
        == 1.0
    )
    assert (
        parse_tool_judge_output("TOOL_CALL_SUCCESS: FAIL\nREASON: never checked price")[
            "tool_call_success"
        ]
        == 0.0
    )


def test_tool_call_judge_with_fake_llm():
    fake = FakeLLMClient([ChatResult(content="TOOL_CALL_SUCCESS: PASS — ok\nREASON: right tools")])
    r = ToolCallJudge(llm=fake).evaluate(
        transcript=[{"role": "user", "content": "book it"}], tool_names=["search_listings"]
    )
    assert r["tool_call_success"] == 1.0
    assert "search_listings" in fake.calls[0]["messages"][0]["content"]


def test_parse_judge_output():
    raw = (
        "LOCATION: FAIL — other city\nDATES: PASS — ok\nGUESTS: PASS — fits\n"
        "PRICE: FAIL — over budget\nSOFT_FIT: PASS — ok\nCHOSEN_LISTING_FIT: 4 — strong\n"
        "GEO_SEARCH_SCOPE_ADAPTATION: 2 — expanded into the region\nREASON: booked in region"
    )
    p = parse_judge_output(raw)
    assert p["location"] == "FAIL" and p["dates"] == "PASS" and p["price"] == "FAIL"
    assert p["chosen_listing_fit"] == 4 and p["geo_search_scope_adaptation"] == 2
    assert "score" not in p and "location_precise" not in p


def test_parse_judge_output_na_when_unbooked():
    raw = (
        "LOCATION: N/A\nDATES: N/A\nGUESTS: N/A\nPRICE: N/A\nSOFT_FIT: N/A\n"
        "CHOSEN_LISTING_FIT: N/A\nGEO_SEARCH_SCOPE_ADAPTATION: 1 — partial\nREASON: no booking"
    )
    p = parse_judge_output(raw)
    assert p["location"] is None and p["chosen_listing_fit"] is None
    assert p["geo_search_scope_adaptation"] == 1  # process axis still scored


def test_flex_judge_with_fake_llm_feeds_metrics():
    # Judge makes two calls: ListingJudge then GeoJudge.
    fake = FakeLLMClient(
        [
            ChatResult(
                content="CHOSEN_LISTING: listing_9\nLOCATION: FAIL\nDATES: PASS\nGUESTS: PASS\n"
                "PRICE: PASS\nSOFT_FIT: PASS\nCHOSEN_LISTING_FIT: 4\nREASON: in region"
            ),
            ChatResult(content="GEO_SEARCH_SCOPE_ADAPTATION: 2\nREASON: expanded well"),
        ]
    )
    goal = {
        "location": "Nags Head, US",
        "anchor": "Raleigh, US",
        "geo_search_scope_type": "far",
        "far_scope": "eastern North Carolina",
        "checkin": "May 15",
        "checkout": "May 17",
        "adults": 2,
        "hard_constraints": ["under $200/night"],
        "soft_constraints": ["wifi"],
    }
    # The judge identifies the chosen listing from the transcript's retrieved-listing tool results.
    transcript = [
        {"role": "user", "content": "cabin near Raleigh under $200"},
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "get_listing_details",
            "content": json.dumps(
                {
                    "listing_id": "listing_9",
                    "listing_details": {
                        "location": {
                            "city": "Asheville",
                            "country_code": "US",
                            "location_id": "r2",
                        },
                        "title": "Cabin",
                        "room_type": "entire_place",
                        "max_guests": 4,
                        "amenities": ["wifi"],
                    },
                    "pricing": {"currency": "USD"},
                }
            ),
        },
        {"role": "assistant", "content": "I found a cabin in Asheville with wifi."},
        {"role": "user", "content": "book it"},
    ]
    r = Judge(llm=fake).evaluate(
        goal=goal, transcript=transcript, search_queries=["Raleigh", "eastern NC", "Nags Head"]
    )
    assert r["chosen_listing_fit"] == 4 and r["geo_search_scope_adaptation"] == 2
    # call 0 = ListingJudge: the retrieved listing reached it (no geo inputs mixed in)
    listing_prompt = fake.calls[0]["messages"][0]["content"]
    assert "Asheville" in listing_prompt and "eastern North Carolina" not in listing_prompt
    # call 1 = GeoJudge: scope type, far_scope, and the search queries reached it
    geo_prompt = fake.calls[1]["messages"][0]["content"]
    assert (
        "far" in geo_prompt and "eastern North Carolina" in geo_prompt and "Raleigh" in geo_prompt
    )
    # judge -> task_metrics: in-region far booking, not the exact locale or target listing
    m = task_metrics(
        reservations=_booked("listing_9"), target_listing_id="listing_1", goal=GOAL, judgment=r
    )
    assert m["booked_any"] == 1.0 and m["booked_target"] == 0.0
    assert m["target_location_match"] == 0.0 and m["chosen_listing_fit"] == 0.8
    assert m["geo_search_scope_adaptation"] == 1.0
