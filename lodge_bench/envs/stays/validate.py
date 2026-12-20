"""Minimal catalog + tasks validation (authoring sanity check).

A small subset of CATALOG.md §8: catalog listings have required fields + unique, well-formed ids;
every task's target/distractor listings exist in the catalog; and each task is SOLVABLE — the
target is available for the task's dates, fits the party, and is quotable.

This is the day-to-day "did we build a coherent, solvable catalog" check.

Run: python -m lodge_bench.envs.stays.validate --catalog <catalog.json> --tasks <tasks.json>
"""

from __future__ import annotations

import re
from pathlib import Path

from . import tools as T
from .db import StaysDB
from .task import GEO_SEARCH_SCOPE_TYPES, load_tasks

_LISTING_ID = re.compile(r"^synth_[0-9]{6,}$")
_REQUIRED_DETAIL = (
    "title",
    "location",
    "property_type",
    "room_type",
    "max_guests",
    "bedrooms",
    "bathrooms",
    "amenities",
)


def validate(catalog_path: str | Path, tasks_path: str | Path) -> list[str]:
    """Return a list of problems (empty == valid)."""
    errors: list[str] = []
    db = StaysDB(catalog_path)

    # --- catalog: id well-formedness + required fields ---
    for lid, rec in db.listings.items():
        if not _LISTING_ID.match(lid):
            errors.append(f"catalog: malformed listing_id {lid!r}")
        d = rec.get("listing_details", {})
        for f in _REQUIRED_DETAIL:
            if f not in d:
                errors.append(f"catalog {lid}: missing listing_details.{f}")
        for grp in ("availability", "pricing", "policies"):
            if grp not in rec:
                errors.append(f"catalog {lid}: missing {grp}")

    # --- tasks: referential integrity + solvability ---
    for t in load_tasks(tasks_path):
        if t.scope_type not in GEO_SEARCH_SCOPE_TYPES:
            errors.append(f"{t.task_id}: bad geo_search_scope_type {t.scope_type!r}")
        for lid in [t.target_listing_id, *t.distractor_listing_ids]:
            if lid not in db.listings:
                errors.append(f"{t.task_id}: listing {lid} not in catalog")
        if t.target_listing_id not in db.listings:
            continue
        ci, co = t.hidden_goal.dates.get("checkin"), t.hidden_goal.dates.get("checkout")
        guests = t.hidden_goal.party.get("adults", 1) + t.hidden_goal.party.get("children", 0)
        q = T.quote_reservation(db, t.target_listing_id, ci, co, guests)
        if "error" in q:
            errors.append(f"{t.task_id}: target not solvable ({q['error']}: {q.get('reason')})")
        elif not q["fits_guests"]:
            errors.append(f"{t.task_id}: target does not fit party of {guests}")
    return errors


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Validate a stays catalog + tasks.")
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--tasks", required=True)
    args = ap.parse_args()

    errors = validate(args.catalog, args.tasks)
    if errors:
        print(f"FAIL: {len(errors)} issue(s)")
        for e in errors[:50]:
            print("  -", e)
        raise SystemExit(1)
    print("OK: catalog + tasks are coherent and solvable")


if __name__ == "__main__":
    main()
