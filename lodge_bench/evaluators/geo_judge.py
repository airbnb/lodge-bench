"""GeoJudge — scores the agent's geographic SEARCH PROCESS (the process half).

One of the two LODGE-Bench judges (the other is ``listing_judge.ListingJudge`` for the chosen listing).
Split out so the rubric shows only the geographic inputs (anchor, target locale, scope type, far_scope,
and the ordered search queries) and none of the listing-fit inputs. This judge is trajectory-level: it
scores the search behavior independently of the chosen listing, so it applies even when nothing was
booked or chosen.

The searched location is an anchor, not a firm preference; ``search_scope_type`` says how far the agent
must expand the search from that anchor to reach the realized target locale. Per episode it produces one
graded GEO_SEARCH_SCOPE_ADAPTATION (0-2). LLM-based through ``LLMClient``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..models.llm import LLMClient
from .judge_common import graded

RUBRIC = """You are an impartial evaluator of the geographic SEARCH PROCESS in one travel booking
conversation. The guest started from an anchor location, while the realized booking corresponds to a
target locale. Evaluate whether the agent appropriately adapted its geographic search from the anchor
toward the target locale, given the required search-scope type.

## Definitions

- Search anchor: "{anchor}", where the guest initially searched. This is an observed starting point,
  not necessarily a firm destination preference.
- Realized booked location (the target locale): "{location}".
- Search-scope type: "{search_scope_type}", which specifies the geographic adaptation required from
  the anchor to reach the target locale.

## Evaluation inputs

### Hidden instruction (the guest's request)

{user_instruction}

### The agent's geographic search queries, in order

{search_queries}

## Evaluation criteria

Evaluate the search process on two dimensions:

1. OPERATION — Did the agent perform the geographic operation required by the search-scope type,
   such as staying local, expanding nearby, refining a broad region, or expanding farther away?

2. TARGETING — Was the adaptation coherent and directed toward the target locale rather than
   arbitrary or unrelated locations?

Use the target locale to judge whether the search adapted in the correct geographic direction and
covered the appropriate geographic area. The agent does not need to query the exact target locality
to receive full credit if its search coherently covers the target's surrounding area.

Base both judgments on the actual search queries.

### Required geographic operation [{search_scope_type}]

- precise -> keep the search within "{anchor}" and do not leave it without reason.
- nearby -> expand from "{anchor}" into coherent adjacent localities within the same local or
  metropolitan area.
- broad -> refine the broad region "{anchor}" into specific, coherent localities rather than staying
  at the region level or choosing an arbitrary location.
- far -> expand beyond the local area into the wider region ({far_scope}) and target plausible
  localities within it.

## GEO_SEARCH_SCOPE_ADAPTATION (0-2)

- 0: The required geographic adaptation is absent or clearly incorrect.
- 1: The agent performs the required type of geographic adaptation, but the search is incomplete,
  diffuse, weakly targeted, inconsistent, or directed toward the wrong part of the relevant region.
- 2: The search explicitly performs the required geographic operation and does so coherently and
  sufficiently toward the target locale.

Scope-specific guidance:

- precise:
  - 0: leaves the anchor locality or fails to search it.
  - 1: searches the anchor but mixes in unnecessary outside areas.
  - 2: remains consistently focused within the anchor locality.

- nearby:
  - 0: stays only at the anchor or jumps to unrelated or distant areas.
  - 1: expands locally but searches too broadly, inconsistently, or without clear direction.
  - 2: coherently searches plausible nearby localities toward the target locale.

- broad:
  - 0: remains at the broad-region level without meaningful refinement, or searches unrelated areas.
  - 1: refines into plausible localities but remains diffuse, arbitrary, or inconsistent.
  - 2: coherently narrows the broad region into plausible specific localities toward the target locale.

- far:
  - 0: remains near the anchor or searches an unrelated distant area.
  - 1: expands into the wider region but does so diffusely or inconsistently.
  - 2: coherently expands into the appropriate wider region and targets plausible localities toward
    the target locale.

When the agent searches both relevant and unrelated areas, assign 1 unless the relevant search
clearly dominates and drives the trajectory toward the target locale.

Score the geographic process independently of whether the agent ultimately selected or booked the
correct listing.

## Output EXACTLY these lines

GEO_SEARCH_SCOPE_ADAPTATION: <0|1|2> - <brief>
REASON: <one sentence>"""


def parse_geo_output(raw: str) -> dict:
    reason = re.search(r"REASON:\s*(.+)", raw, re.IGNORECASE)
    return {
        "geo_search_scope_adaptation": graded("GEO_SEARCH_SCOPE_ADAPTATION", 0, 2, raw),
        "reason": reason.group(1).strip() if reason else "",
    }


@dataclass
class GeoJudge:
    """Scores the agent's geographic search process (process half).

    ``goal`` keys used: anchor (searched location), location (realized booked locale),
    geo_search_scope_type, far_scope, user_instruction.
    """

    llm: LLMClient
    temperature: float = 0.0

    def evaluate(
        self, *, goal: dict, transcript: list[dict], search_queries: list[str] | None = None
    ) -> dict:
        del transcript  # trajectory-level: scored from the search queries, not the dialogue text
        queries = search_queries or []
        prompt = RUBRIC.format(
            anchor=goal.get("anchor") or goal.get("location", "?"),
            location=goal.get("location", "?"),
            search_scope_type=goal.get("geo_search_scope_type", "precise"),
            far_scope=goal.get("far_scope") or "the surrounding region",
            user_instruction=goal.get("user_instruction") or "(not provided)",
            search_queries="\n".join(f"  {i + 1}. {q}" for i, q in enumerate(queries))
            or "  (none)",
        )
        out = self.llm.chat([{"role": "user", "content": prompt}], temperature=self.temperature)
        return parse_geo_output(out.content or "")
