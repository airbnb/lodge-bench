"""Stays task schema + loader.

Follows CATALOG.md §7 (task grounding: target/distractor listings, dates+party, hard/soft
constraints, flexibility). The `hidden_goal` fields (location / room / hard / soft constraints plus
the geographic axis) are what the user simulator and the judge consume.

Deliberate v1 simplifications (design choices, not specified by CATALOG.md):
- No separate `evaluation` block — success is mechanical: book the target listing. So
  `book_target_id == target_listing_id`, and the judge's scope mode == geo_search_scope_type;
  both are derived, not stored.
- CATALOG.md §7's "expected tool actions" / "final-state assertions" (tau-bench canonical action
  sequences) are deferred; v1 scores with booked_any + booked_target.
- Expression-vagueness is NOT a task field — it is a run-level axis applied by the simulator.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# How far the agent must expand the geographic search from the anchor to reach the booking.
GEO_SEARCH_SCOPE_TYPES = ("precise", "nearby", "broad", "far")


@dataclass
class HiddenGoal:
    """The guest's goal. `instruction` drives the user simulator; the structured fields drive
    filtering/judging. Location / room / hard / soft constraints plus the geographic axis."""

    instruction: str  # free-text, shown to the user simulator (flex_aware)
    geo_search_scope_type: (
        str  # "precise" | "nearby" | "broad" | "far" — the geographic search axis
    )
    party: dict  # {"adults": int, "children": int, "pets": int}
    dates: dict  # {"checkin": "YYYY-MM-DD", "checkout": "YYYY-MM-DD"}
    hard_constraints: list = field(default_factory=list)
    soft_constraints: list = field(default_factory=list)
    # The searched location (anchor): where the guest started searching. Not a firm preference.
    searched_location: str | None = None
    # For `far`: a classifier-named sub-national region spanning the anchor and the booking. None otherwise.
    far_scope: str | None = None


@dataclass
class StaysTask:
    task_id: str
    hidden_goal: HiddenGoal
    target_listing_id: str  # booking it for the goal's dates + party == success (booked_target)
    distractor_listing_ids: list = field(default_factory=list)
    success_criterion: str = ""  # human-readable (from goal-gen Stage 2)
    metadata: dict = field(default_factory=dict)  # free-form annotations (wants, pair_id, ...)

    @property
    def scope_type(self) -> str:
        return self.hidden_goal.geo_search_scope_type


def _hidden_goal(g: dict) -> HiddenGoal:
    # "search_scope_type" is the current key; fall back to the pre-rename "location_flexibility".
    return HiddenGoal(
        instruction=g["instruction"],
        geo_search_scope_type=g.get("search_scope_type", g.get("location_flexibility", "precise")),
        party=g["party"],
        dates=g["dates"],
        hard_constraints=g.get("hard_constraints", []),
        soft_constraints=g.get("soft_constraints", []),
        searched_location=g.get("searched_location"),
        far_scope=g.get("far_scope"),
    )


def _task(t: dict) -> StaysTask:
    grounding = t["grounding"]
    return StaysTask(
        task_id=t["task_id"],
        hidden_goal=_hidden_goal(t["hidden_goal"]),
        target_listing_id=grounding["target_listing_id"],
        distractor_listing_ids=grounding.get("distractor_listing_ids", []),
        success_criterion=t.get("success_criterion", ""),
        metadata=t.get("metadata", {}),
    )


def load_tasks(path: str | Path) -> list[StaysTask]:
    """Load tasks.json (a list of task records) into StaysTask objects."""
    raw = json.loads(Path(path).read_text())
    return [_task(t) for t in raw]
