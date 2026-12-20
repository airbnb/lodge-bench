"""The published configuration is the default everywhere, and ``aggregate`` computes the published
tables' statistics. Offline, no network.
"""

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from lodge_bench.aggregate import aggregate, format_stat
from lodge_bench.envs.stays.db import StaysDB
from lodge_bench.evaluators.simulator import VAGUENESS_DIRECTIVES, UserSimulator, run_episode
from lodge_bench.models.llm import ChatResult, FakeLLMClient
from lodge_bench.models.openai_client import OpenAIClient
from lodge_bench.run import evaluate_task, run_catalog, run_task

RELEASE = Path(__file__).resolve().parent.parent / "data" / "releases" / "stays_v1"
USER = ChatResult(content="<label>SEARCH</label><content>somewhere quiet in June</content>")

# --- defaults ---


@pytest.mark.parametrize("fn", [run_episode, evaluate_task, run_task, run_catalog])
def test_entry_points_default_to_the_published_configuration(fn):
    params = inspect.signature(fn).parameters
    assert params["max_turns"].default == 20
    assert params["vagueness_level"].default == "L1"


def test_user_simulator_defaults_to_l1():
    sim = UserSimulator(FakeLLMClient([]), "goal")
    assert VAGUENESS_DIRECTIVES["L1"].strip() in sim.system_prompt
    # The un-leveled natural prompt stays available, but only when asked for explicitly.
    natural = UserSimulator(FakeLLMClient([]), "goal", vagueness_level=None).system_prompt
    assert all(d.strip() not in natural for d in VAGUENESS_DIRECTIVES.values())


def test_evaluate_task_with_defaults_runs_l1_for_up_to_20_turns():
    db = StaysDB(RELEASE / "catalog.json")
    task = json.loads((RELEASE / "tasks.json").read_text())[0]
    user = FakeLLMClient([USER] * 25)
    out = evaluate_task(
        db,
        task,
        agent_llm=FakeLLMClient([ChatResult(content="Tell me more?")] * 25),
        user_llm=user,
        judge_llm=FakeLLMClient(
            [ChatResult(content="CHOSEN_LISTING: none"), ChatResult(content="")]
        ),
    )
    assert out["outcome"] == "max_turns"
    assert sum(m["role"] == "user" for m in out["transcript"]) == 20
    assert VAGUENESS_DIRECTIVES["L1"].strip() in user.calls[0]["messages"][0]["content"]


def test_openai_client_forwards_extra_body():
    seen = {}

    def create(**kw):
        seen.update(kw)
        msg = SimpleNamespace(content="hi", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    body = {"chat_template_kwargs": {"enable_thinking": False}}
    OpenAIClient(model="m", client=fake, extra_body=body).chat([{"role": "user", "content": "x"}])
    assert seen["extra_body"] == body


# --- aggregate ---


def _task(tid, scope):
    return {"task_id": tid, "hidden_goal": {"search_scope_type": scope}}


def _ok(tid, **m):
    return {"task_id": tid, "metrics": m}


def _err(tid):
    return {"task_id": tid, "error": "BadRequestError: content filter"}


TASKS = [_task(f"p{i}", "precise") for i in range(100)] + [_task("n0", "nearby")]


def _run(n_target, extra=()):
    """One run over the 100 precise tasks with ``n_target`` booked targets, plus ``extra`` results."""
    return [_ok(f"p{i}", booked_target=float(i < n_target)) for i in range(100)] + list(extra)


def test_sample_sd_reproduces_a_published_cell():
    # Qwen3.5-35B-A3B, precise, Booked Target: 93.3 ± 0.6 = runs of 93, 93, 94 with the sample SD.
    # (The population SD would print 0.5.)
    agg = aggregate([_run(93), _run(93), _run(94)], TASKS[:100], paper_units=True)
    assert format_stat(agg["summary"]["precise"]["booked_target"]) == "93.3 ± 0.6"


def test_errors_are_excluded_by_default_and_always_counted():
    runs = [_run(90, [_err("n0")]), _run(90, [_ok("n0", booked_target=1.0)])]
    agg = aggregate(runs, TASKS)
    assert [pr["nearby"]["n_errors"] for pr in agg["per_run"]] == [1, 0]
    assert [pr["overall"]["n"] for pr in agg["per_run"]] == [100, 101]
    # run 0 has no scored nearby episode, so only run 1 contributes to nearby
    assert agg["summary"]["nearby"]["booked_target"] == {"mean": 1.0, "sd": None, "n_runs": 1}
    assert agg["summary"]["precise"]["booked_target"]["n_runs"] == 2
    zero = aggregate(runs, TASKS, errors="zero")
    assert zero["summary"]["nearby"]["booked_target"]["mean"] == 0.5


def test_overall_is_pooled_not_the_mean_of_scopes():
    # 100 precise at 90% and 1 nearby at 0%: pooled = 90/101, the scope mean would be 45%.
    agg = aggregate([_run(90, [_ok("n0", booked_target=0.0)])], TASKS)
    assert agg["summary"]["overall"]["booked_target"]["mean"] == pytest.approx(90 / 101)


def test_paper_units():
    tasks = [_task("a", "broad")]
    run = [_ok("a", booked_any=1.0, chosen_listing_fit=0.8, geo_search_scope_adaptation=0.5)]
    s = aggregate([run], tasks, paper_units=True)["summary"]["broad"]
    assert s["booked_any"]["mean"] == 100.0
    assert s["chosen_listing_fit"]["mean"] == pytest.approx(4.0)
    assert s["geo_search_scope_adaptation"]["mean"] == pytest.approx(1.0)
    assert format_stat(s["booked_any"]) == "100.0"  # one run: no ± part


def test_metric_missing_from_some_results_averages_over_the_rest():
    tasks = [_task("a", "precise"), _task("b", "precise")]
    run = [_ok("a", booked_target=1.0, tool_call_success=1.0), _ok("b", booked_target=0.0)]
    s = aggregate(run, tasks)["summary"]["overall"]
    assert s["tool_call_success"]["mean"] == 1.0 and s["booked_target"]["mean"] == 0.5


@pytest.mark.parametrize(
    "runs, msg",
    [
        ([[_ok("p0", booked_target=1.0)], [_ok("p1", booked_target=1.0)]], "different task sets"),
        ([[_ok("zz", booked_target=1.0)]], "not in tasks"),
        ([[_ok("p0", booked_target=1.0), _ok("p0", booked_target=0.0)]], "duplicate"),
    ],
)
def test_aggregate_rejects_mismatched_runs(runs, msg):
    with pytest.raises(ValueError, match=msg):
        aggregate(runs, TASKS)


def test_aggregate_rejects_unknown_error_mode():
    with pytest.raises(ValueError):
        aggregate([_run(1)], TASKS, errors="drop")


def test_task_without_a_scope_type_is_grouped_as_unknown():
    tasks = [_task("a", "precise"), {"task_id": "b", "hidden_goal": {}}]
    agg = aggregate([_ok("a", booked_target=1.0), _ok("b", booked_target=0.0)], tasks)
    assert set(agg["summary"]) == {"overall", "precise", "unknown"}
