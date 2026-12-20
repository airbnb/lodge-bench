"""Run one LODGE-Bench task end-to-end: episode -> judge -> metrics.

``evaluate_task`` is the API (pass your own ``LLMClient`` adapters). ``booked_any`` / ``booked_target``
are ground truth from the env reservation. The Judge identifies the CHOSEN listing from the
transcript (the reserved listing, or the one the guest selected without a formal booking) and scores
its fit + the agent's geographic search process; it runs every episode. The package is provider-
agnostic: ``lodge_bench.models.openai_client.OpenAIClient`` is a reference adapter for any OpenAI-compatible
endpoint, and any other provider only needs to implement ``lodge_bench.models.llm.LLMClient``.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .envs.stays.db import StaysDB
from .evaluators.judge import Judge
from .evaluators.judge_common import retrieved_listings
from .evaluators.metrics import task_metrics
from .evaluators.simulator import (
    DEFAULT_BOOK_GRACE_TURNS,
    DEFAULT_MAX_TURNS,
    DEFAULT_STALL_TURNS,
    DEFAULT_VAGUENESS_LEVEL,
    run_episode,
    run_recall,
    run_single_shot,
)
from .evaluators.tool_judge import ToolCallJudge
from .evaluators.tool_metrics import has_tool_call
from .models.llm import LLMClient


def _reference_location(db: StaysDB, target_id: str) -> str:
    loc = db.get(target_id)["listing_details"]["location"]
    cc = loc.get("country_code")
    return f"{loc['city']}, {cc}" if cc else loc["city"]


def _search_queries(transcript: list[dict]) -> list[str]:
    """The geographic scope the agent searched: the ``city`` arg of each ``search_listings`` call."""
    queries = []
    for m in transcript:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") == "search_listings":
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except (ValueError, TypeError):
                    args = {}
                city = args.get("city")
                queries.append(str(city) if city else "(no city filter)")
    return queries


def _target_retrieved(transcript: list[dict], target_id: str) -> float:
    """1.0 if the gold target listing was retrieved in any tool (search) result -- the deterministic
    "did the agent's search reach the target" signal. Error analysis shows this is the binding
    constraint: the target surfaces only ~1/3 of the time, but agents recover it ~90%+ once it does.

    Exact ``listing_id`` match via ``retrieved_listings`` (which parses the tool payloads): a plain
    substring test over the serialized content over-credits when ids share a prefix (target
    ``listing_1`` would match ``listing_10`` / ``listing_100``) or when the id merely appears in prose."""
    return 1.0 if str(target_id) in retrieved_listings(transcript) else 0.0


def _goal_view(db: StaysDB, goal: dict, target: str) -> dict:
    """The judge's-eye view of the task goal: locations (target locale + search anchor), the scope
    type + far_scope, the free-text instruction, dates, and party. Built the same way for a live
    episode (``evaluate_task``) and for a rejudge of a stored transcript (``judge_transcript``)."""
    party = goal.get("party", {})
    return {
        "location": _reference_location(db, target),
        "anchor": goal.get("searched_location"),
        "geo_search_scope_type": goal.get(
            "search_scope_type", goal.get("location_flexibility", "precise")
        ),
        "far_scope": goal.get("far_scope"),
        "user_instruction": goal.get("instruction"),
        "checkin": goal["dates"]["checkin"],
        "checkout": goal["dates"]["checkout"],
        "adults": party.get("adults", 1),
        "children": party.get("children", 0),
        "pets": party.get("pets", 0),
        "hard_constraints": goal.get("hard_constraints", []),
        "soft_constraints": goal.get("soft_constraints", []),
    }


def evaluate_task(
    db: StaysDB,
    task: dict,
    *,
    agent_llm: LLMClient,
    user_llm: LLMClient,
    judge_llm: LLMClient,
    tool_judge_llm: LLMClient | None = None,
    vagueness_level: str | None = DEFAULT_VAGUENESS_LEVEL,
    detail_mode: str = "full",
    max_turns: int = DEFAULT_MAX_TURNS,
    stall_turns: int = DEFAULT_STALL_TURNS,
    book_grace_turns: int = DEFAULT_BOOK_GRACE_TURNS,
    episode_mode: str = "dialogue",
    extra_tools: tuple[str, ...] = (),
) -> dict:
    """Run + score one task. Returns {metrics, reservation, reservations, judged, transcript, outcome}.

    ``reservation`` is the single live booking (None if none or several); ``reservations`` is every
    record made, cancelled ones included, so a stored result can be audited or re-scored.

    Pass ``tool_judge_llm`` to add the graded ``tool_call_success`` (ToolCallJudge, one extra LLM
    call). ``has_tool_call`` is always emitted mechanically.
    """
    goal = task["hidden_goal"]
    target = task["grounding"]["target_listing_id"]
    if episode_mode == "dialogue":
        ep = run_episode(
            db,
            goal["instruction"],
            agent_llm=agent_llm,
            user_llm=user_llm,
            vagueness_level=vagueness_level,
            detail_mode=detail_mode,
            max_turns=max_turns,
            stall_turns=stall_turns,
            book_grace_turns=book_grace_turns,
            extra_tools=extra_tools,
        )
    elif episode_mode == "single_shot":
        ep = run_single_shot(
            db,
            goal["instruction"],
            agent_llm=agent_llm,
            detail_mode=detail_mode,
            extra_tools=extra_tools,
        )
    elif episode_mode == "recall":
        ep = run_recall(goal["instruction"], agent_llm=agent_llm)
    else:
        raise ValueError(
            f"unknown episode_mode {episode_mode!r}; known: dialogue, single_shot, recall"
        )
    res = ep["reservation"]

    # The judge runs every episode: it identifies the chosen listing from the transcript and scores
    # it (chosen may exist even without a booking), plus the search process. booked_any/booked_target
    # stay mechanical from the reservation in task_metrics.
    judged = (
        {}
        if episode_mode == "recall"  # no booking and no search: nothing for the judge to score
        else Judge(judge_llm).evaluate(
            goal=_goal_view(db, goal, target),
            transcript=ep["transcript"],
            search_queries=_search_queries(ep["transcript"]),
        )
    )

    metrics = task_metrics(
        reservations=ep["reservations"], target_listing_id=target, goal=goal, judgment=judged
    )
    metrics["has_tool_call"] = has_tool_call(ep["transcript"])
    metrics["target_retrieved"] = _target_retrieved(ep["transcript"], target)
    if tool_judge_llm is not None:
        tj = ToolCallJudge(tool_judge_llm).evaluate(
            transcript=ep["transcript"], tool_names=ep["tool_names"]
        )
        metrics["tool_call_success"] = tj["tool_call_success"]
        judged = {**judged, "tool_reason": tj["reason"]}
    return {
        "metrics": metrics,
        "reservation": res,
        "judged": judged,
        "reservations": ep["reservations"],
        "transcript": ep["transcript"],
        "outcome": ep["outcome"],
    }


def judge_transcript(
    db: StaysDB, task: dict, transcript: list[dict], *, judge_llm: LLMClient
) -> dict:
    """Score an EXISTING transcript with the Judge, without re-running the episode.

    Rebuilds the judge's goal view from the task (identically to ``evaluate_task``) and judges the
    given transcript. Used by the rejudge harness to A/B a judge change on frozen episodes: same
    transcripts in, only the judge differs, so any score movement is the judge's.
    """
    goal = task["hidden_goal"]
    target = task["grounding"]["target_listing_id"]
    return Judge(judge_llm).evaluate(
        goal=_goal_view(db, goal, target),
        transcript=transcript,
        search_queries=_search_queries(transcript),
    )


def reservations_from_transcript(transcript: list[dict]) -> list[dict]:
    """Rebuild the episode's final reservation records from the tool results in a transcript.

    Every reservation tool result (create / cancel / get) carries the full record; the latest one per
    ``reservation_id`` is its final state. Matched on the payload, not the tool-message ``name``, which
    the OpenAI wire format does not require. Lets stored episodes be re-scored without re-running them.
    """
    final: dict = {}
    for m in transcript:
        if m.get("role") != "tool":
            continue
        try:
            rec = json.loads(m.get("content") or "")
        except (ValueError, TypeError):
            continue
        if isinstance(rec, dict) and {"reservation_id", "listing_id", "status"} <= rec.keys():
            final[rec["reservation_id"]] = rec
    return list(final.values())


def rescore_result(task: dict, result: dict) -> dict:
    """Recompute ``evaluate_task``-style metrics for a stored result ({transcript, judged, ...}) with
    the current metric definitions. Mechanical only: reuses the stored judgment, no LLM calls.

    Episodes recorded before live-booking termination ended at the first reservation even if it was
    cancelled; those re-score as no booking, since the continuation was never run.
    """
    transcript = result["transcript"]
    reservations = reservations_from_transcript(transcript)
    booked = result.get("reservation") or result.get("outcome") in ("booked", "multiple_bookings")
    if booked and not reservations:
        # The stored run booked (one or several), but no reservation record is visible in its tool
        # results: the transcript format differs, and re-scoring would silently report no booking.
        raise ValueError(f"no reservation records in transcript of {task.get('task_id')}")
    metrics = task_metrics(
        reservations=reservations,
        target_listing_id=task["grounding"]["target_listing_id"],
        goal=task["hidden_goal"],
        judgment=result.get("judged") or {},
    )
    metrics["has_tool_call"] = has_tool_call(transcript)
    metrics["target_retrieved"] = _target_retrieved(
        transcript, task["grounding"]["target_listing_id"]
    )
    if "tool_call_success" in (result.get("metrics") or {}):
        metrics["tool_call_success"] = result["metrics"]["tool_call_success"]
    return metrics


def _task_scope(task: dict):
    g = task.get("hidden_goal") or {}
    return g.get("search_scope_type") or g.get("location_flexibility")


def select_tasks(
    tasks: list[dict],
    *,
    per_scope: dict | None = None,
    limit: int | None = None,
    seed: int = 0,
    direction: str = "undirected_only",
):
    """Pick which tasks to run from a full task set (the catalog stays complete either way).

    ``per_scope`` = {scope_type: n} samples n tasks per scope type (min with available); otherwise
    ``limit`` takes the first ``limit``. Deterministic given ``seed``. The idea (design decision B):
    build one full catalog + full task set, and sample only *which tasks to run* here at run time.

    ``direction`` selects on the location-specificity axis — nearby/broad tasks carry variant twins
    (a firm ``direction`` cue and/or a soft ``locality`` mention) linked to their base ("none") by
    ``metadata.pair_id``:
      - ``"undirected_only"`` (default): the core condition, base ``none`` tasks only (locality hidden).
      - ``"directed_only"``: only the ``direction`` variant.
      - ``"paired"``: sample the base tasks, then attach each pick's ``direction`` twin — matched
        ±direction A/B (join on ``pair_id``).
      - ``"ladder"``: sample the base tasks, then attach BOTH the ``direction`` and ``locality`` twins
        — the full location-specificity triple (none/direction/locality) joined on ``pair_id``.
    """
    import random

    def _spec(t: dict) -> str:
        # location-specificity: none / direction / locality. Falls back to the legacy
        # direction_specified flag so pre-migration task sets still select.
        g = t.get("hidden_goal") or {}
        return g.get("location_specificity") or (
            "direction" if g.get("direction_specified") else "none"
        )

    def _pair(t: dict):
        return (t.get("metadata") or {}).get("pair_id")

    def _sample(pool: list[dict]) -> list[dict]:
        if per_scope:
            rng = random.Random(seed)
            by: dict = {}
            for t in pool:
                by.setdefault(_task_scope(t), []).append(t)
            out: list = []
            for sc, n in per_scope.items():
                bucket = list(by.get(sc, []))
                rng.shuffle(bucket)
                out.extend(bucket[:n])
            rng.shuffle(out)
            return out
        return pool[:limit] if limit else list(pool)

    if direction in ("paired", "ladder"):
        want = ("direction",) if direction == "paired" else ("direction", "locality")
        twins: dict = {}
        for t in tasks:
            if _spec(t) in want and _pair(t) is not None:
                twins.setdefault(_pair(t), []).append(t)
        out: list = []
        for t in _sample([t for t in tasks if _spec(t) == "none"]):
            out.append(t)
            out.extend(twins.get(_pair(t), []))
        return out
    if direction == "undirected_only":
        tasks = [t for t in tasks if _spec(t) == "none"]
    elif direction == "directed_only":
        tasks = [t for t in tasks if _spec(t) == "direction"]
    else:
        raise ValueError(
            f"unknown direction {direction!r}; use undirected_only|directed_only|paired|ladder"
        )
    return _sample(tasks)


def run_task(
    task: dict,
    catalog_path: str | Path,
    *,
    agent_llm: LLMClient,
    user_llm: LLMClient,
    judge_llm: LLMClient,
    tool_judge_llm: LLMClient | None = None,
    vagueness_level: str | None = DEFAULT_VAGUENESS_LEVEL,
    detail_mode: str = "full",
    max_turns: int = DEFAULT_MAX_TURNS,
    stall_turns: int = DEFAULT_STALL_TURNS,
    book_grace_turns: int = DEFAULT_BOOK_GRACE_TURNS,
    episode_mode: str = "dialogue",
    extra_tools: tuple[str, ...] = (),
) -> dict:
    """Score one task over a fresh StaysDB built from ``catalog_path`` (fresh calendar per task)."""
    return evaluate_task(
        StaysDB(catalog_path),
        task,
        agent_llm=agent_llm,
        user_llm=user_llm,
        judge_llm=judge_llm,
        tool_judge_llm=tool_judge_llm,
        vagueness_level=vagueness_level,
        detail_mode=detail_mode,
        max_turns=max_turns,
        stall_turns=stall_turns,
        book_grace_turns=book_grace_turns,
        episode_mode=episode_mode,
        extra_tools=extra_tools,
    )


def run_catalog(
    catalog_dir: str | Path,
    *,
    agent_llm: LLMClient,
    user_llm: LLMClient,
    judge_llm: LLMClient,
    tool_judge_llm: LLMClient | None = None,
    per_scope: dict | None = None,
    limit: int | None = None,
    seed: int = 0,
    vagueness_level: str | None = DEFAULT_VAGUENESS_LEVEL,
    detail_mode: str = "full",
    max_turns: int = DEFAULT_MAX_TURNS,
    stall_turns: int = DEFAULT_STALL_TURNS,
    book_grace_turns: int = DEFAULT_BOOK_GRACE_TURNS,
    episode_mode: str = "dialogue",
    extra_tools: tuple[str, ...] = (),
    max_workers: int = 1,
    progress: bool = True,
    checkpoint_path: str | Path | None = None,
) -> list[dict]:
    """Run tasks from ``catalog_dir`` (``tasks.json`` + the full ``catalog.json``). Returns one result
    per task: ``evaluate_task``'s output ({metrics, reservation, judged, transcript}) plus ``task_id``,
    or ``{task_id, error}`` on a per-episode failure.

    The catalog is always searched in full; ``per_scope`` / ``limit`` only choose *which tasks to run*
    (see ``select_tasks``). ``max_workers`` > 1 runs episodes concurrently (each builds its own StaysDB;
    no shared state), bounded by the LLM rate limit.
    """
    catalog_dir = Path(catalog_dir)
    catalog_path = catalog_dir / "catalog.json"
    tasks = json.loads((catalog_dir / "tasks.json").read_text())
    tasks = select_tasks(tasks, per_scope=per_scope, limit=limit, seed=seed)

    total = len(tasks)
    results: list = [None] * total
    n_booked_any = n_booked_target = n_err = n_done = 0
    t_start = time.time()
    try:
        from tqdm.auto import tqdm

        bar = tqdm(total=total, desc="episodes") if progress else None
    except Exception:
        bar = None

    def _one(idx: int, task: dict):
        try:
            out = run_task(
                task,
                catalog_path,
                agent_llm=agent_llm,
                user_llm=user_llm,
                judge_llm=judge_llm,
                tool_judge_llm=tool_judge_llm,
                vagueness_level=vagueness_level,
                detail_mode=detail_mode,
                max_turns=max_turns,
                stall_turns=stall_turns,
                book_grace_turns=book_grace_turns,
                episode_mode=episode_mode,
                extra_tools=extra_tools,
            )
            out["task_id"] = task.get("task_id")
            return idx, out
        except Exception as e:  # noqa: BLE001 - isolate per-episode failures (e.g. content filter)
            return idx, {"task_id": task.get("task_id"), "error": f"{type(e).__name__}: {e}"}

    def _report(idx, res):
        nonlocal n_booked_any, n_booked_target, n_err, n_done
        results[idx] = res
        n_done += 1
        if "error" in res:
            n_err += 1
        else:
            m = res.get("metrics", {})
            n_booked_any += int(m.get("booked_any") or 0)
            n_booked_target += int(m.get("booked_target") or 0)
        if bar is not None:
            bar.update(1)
            bar.set_postfix(booked_any=n_booked_any, booked_target=n_booked_target, err=n_err)
        elif progress and (n_done % 10 == 0 or n_done == total):
            print(
                f"{n_done}/{total}  booked_any={n_booked_any} booked_target={n_booked_target} err={n_err}",
                flush=True,
            )
        if checkpoint_path and (n_done % 25 == 0 or n_done == total):
            Path(checkpoint_path).write_text(
                json.dumps([r for r in results if r is not None], default=str)
            )

    if max_workers and max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_one, i, t) for i, t in enumerate(tasks)]
            for fut in as_completed(futs):
                _report(*fut.result())
    else:
        for i, t in enumerate(tasks):
            _report(*_one(i, t))

    if bar is not None:
        bar.close()
    if progress:
        print(
            f"done: {total} episodes in {time.time() - t_start:.0f}s "
            f"| booked_any={n_booked_any} booked_target={n_booked_target} err={n_err}",
            flush=True,
        )
    return results


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(
        "Provide LLMClient adapters and call lodge_bench.run.run_catalog(...) or evaluate_task(...); see README.md. "
        "A reference OpenAI-compatible adapter is in lodge_bench.models.openai_client."
    )
