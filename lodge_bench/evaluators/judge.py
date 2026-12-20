"""Judge — the two-judge wrapper over ``ListingJudge`` + ``GeoJudge``.

LODGE-Bench scores an episode on two independent axes, and each has its own single-purpose judge with its
own rubric (so the published prompts show only the inputs they use):
  - ``listing_judge.ListingJudge`` — the CHOSEN listing vs the goal (outcome): per-axis LOCATION /
    DATES / GUESTS / PRICE / SOFT_FIT + a graded CHOSEN_LISTING_FIT (1-5).
  - ``geo_judge.GeoJudge`` — the agent's geographic SEARCH PROCESS: a graded
    GEO_SEARCH_SCOPE_ADAPTATION (0-2), trajectory-level (scored even when nothing was chosen).

``Judge`` runs both (two LLM calls) and merges their outputs into the single judgment dict that
``task_metrics`` consumes — the same keys the old single-prompt judge produced, so ``run.py`` /
``task_metrics`` / the workflow are unchanged. The exact-listing match (``booked_target``) is computed
mechanically from the reservation in ``task_metrics``; both judges are BLIND to which listing is the
target. Use ``ListingJudge`` or ``GeoJudge`` directly if you only need one axis.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models.llm import LLMClient
from .geo_judge import GeoJudge, parse_geo_output
from .listing_judge import ListingJudge, parse_listing_output


def parse_judge_output(raw: str) -> dict:
    """Union parser over one combined judge string (back-compat / testing helper).

    The live path uses the two focused parsers (``parse_listing_output`` + ``parse_geo_output``); this
    merges them so a single blob carrying both axes' lines still parses to the canonical judgment dict.
    """
    listing = parse_listing_output(raw)
    geo = parse_geo_output(raw)
    return {**listing, "geo_search_scope_adaptation": geo["geo_search_scope_adaptation"]}


@dataclass
class Judge:
    """Runs ``ListingJudge`` then ``GeoJudge`` and merges into one judgment dict.

    ``goal`` keys: location (realized booked locale), anchor (searched location), geo_search_scope_type,
    far_scope, user_instruction, checkin, checkout, adults, children, pets.
    """

    llm: LLMClient
    temperature: float = 0.0

    def evaluate(
        self, *, goal: dict, transcript: list[dict], search_queries: list[str] | None = None
    ) -> dict:
        listing = ListingJudge(self.llm, self.temperature).evaluate(
            goal=goal, transcript=transcript
        )
        geo = GeoJudge(self.llm, self.temperature).evaluate(
            goal=goal, transcript=transcript, search_queries=search_queries
        )
        reason = "; ".join(r for r in (listing.get("reason"), geo.get("reason")) if r)
        return {
            **listing,
            "geo_search_scope_adaptation": geo["geo_search_scope_adaptation"],
            "reason": reason,
        }
