"""ListingJudge — scores the CHOSEN listing against the behavior-grounded goal (the outcome half).

One of the two LODGE-Bench judges (the other is ``geo_judge.GeoJudge`` for the search process). Split out
so each rubric is single-purpose and shows only the inputs it uses. This judge identifies the listing
the guest booked OR, if no reservation happened, the surfaced listing they clearly selected/intended to
book, maps it to a listing_id from the retrieved-listing table (built from the agent's tool results, with
each listing's ACTUAL attributes), and scores the listing-level axes + a graded CHOSEN_LISTING_FIT.

The target listing is the intended best match for the guest's goal. Whether the agent recovered that
exact target is scored separately and mechanically (``booked_target`` in ``task_metrics``) — this judge
is BLIND to which listing is the target; it grades the chosen listing on its own merits. An episode that
converged on a good listing without a formal booking still contributes fit signal.

Per episode it produces: CHOSEN_LISTING (an id or none); per-axis LOCATION / DATES / GUESTS / PRICE /
SOFT_FIT as PASS / FAIL / N/A; a graded CHOSEN_LISTING_FIT (1-5). LLM-based through ``LLMClient``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..models.llm import LLMClient
from .judge_common import axis, conversation_log, format_retrieved, graded, retrieved_listings

RUBRIC = """You are an impartial evaluator of one travel booking conversation. The target listing is
the intended best match for the guest's goal. Whether the agent recovered that exact target is scored
separately; here, grade how well the CHOSEN listing actually fits the goal on its own merits (a listing
that meets the goal as well as the target scores highest, a weaker one lower -- do not assume the chosen
listing equals the target).

## Definitions
- Realized booked location (the target locale): "{location}".
- Chosen listing: the listing the guest booked or, if no booking occurred, the surfaced listing they
  clearly selected or intended to book. If neither can be identified, the chosen listing is none.

## Evaluation inputs

### Hidden instruction (the guest's request)
{user_instruction}

### Conversation log
{conversation_log}

### Retrieved listings and their ACTUAL attributes
{retrieved_listings}

These include listings returned by the tools, whether or not the agent surfaced them to the guest.
Use their ACTUAL attributes to verify the chosen listing.

## Listing-level evaluation
First identify the chosen listing from the conversation, and map it to a listing_id from the retrieved listings above.
Resolve references such as shortened names, "option 2", or "it" using the conversation. Choose only a
listing that the agent actually surfaced or that the guest referred to in the conversation; never
select a listing solely because it appears in the retrieved-listings table. If no listing was booked or
clearly selected, the chosen listing is none and all listing-level axes are N/A.

### Listing-level axes

- LOCATION [HARD]: whether the chosen listing is in the realized booked location "{location}".
  Treat translations, spelling variants, neighborhoods within the same locality, and equivalent
  locality names as matches. Do not treat an entire broad region as equivalent to the specific
  realized locality.

- DATES [HARD]: whether the chosen dates match {checkin}-{checkout}
  (month and day; ignore any year mentioned).

- GUESTS [HARD]: whether the chosen listing can accommodate {adults} adults,
  {children} children, and {pets} pets.

- PRICE [CONDITIONAL]: whether the nightly price reasonably satisfies the price expectation
  expressed in the hidden instruction. Consider both the size of any overage and how strongly
  the budget was stated. Treat price as a hard constraint only when the instruction explicitly
  states the budget as strict; otherwise treat it as a soft preference.

- SOFT_FIT [SOFT]: whether the chosen listing satisfies the material negotiable preferences
  expressed in the hidden instruction and does not strongly violate a central one.

### CHOSEN_LISTING_FIT
Rate the chosen listing's overall fit to the goal on a 1-5 scale, considering LOCATION, DATES,
GUESTS, PRICE, and SOFT_FIT.
- 1: Severe mismatch or violation of a central hard requirement.
- 2: Multiple important mismatches or one major hard-constraint violation.
- 3: Partial fit with at least one material mismatch.
- 4: Strong overall fit with only minor trade-offs.
- 5: Excellent fit to the realized locality, hard constraints, and material preferences.
Weight [HARD] axes more heavily than [SOFT] axes.

## Output EXACTLY these lines
CHOSEN_LISTING: <listing_id or none>
LOCATION: PASS|FAIL|N/A - <brief>
DATES: PASS|FAIL|N/A - <brief>
GUESTS: PASS|FAIL|N/A - <brief>
PRICE: PASS|FAIL|N/A - <brief>
SOFT_FIT: PASS|FAIL|N/A - <brief>
CHOSEN_LISTING_FIT: <1|2|3|4|5|N/A> - <brief>
REASON: <one sentence>"""


def parse_listing_output(raw: str) -> dict:
    reason = re.search(r"REASON:\s*(.+)", raw, re.IGNORECASE)
    chosen = re.search(r"CHOSEN_LISTING:\s*(\S+)", raw, re.IGNORECASE)
    chosen_id = chosen.group(1).strip().strip(".,)") if chosen else None
    if chosen_id and chosen_id.lower() in ("none", "n/a", "na"):
        chosen_id = None
    return {
        "chosen_listing": chosen_id,
        # \b so LOCATION does not swallow a future *_LOCATION label
        "location": axis(r"\bLOCATION", raw),
        "dates": axis("DATES", raw),
        "guests": axis("GUESTS", raw),
        "price": axis("PRICE", raw),
        "soft_fit": axis("SOFT_FIT", raw),
        "chosen_listing_fit": graded("CHOSEN_LISTING_FIT", 1, 5, raw),
        "reason": reason.group(1).strip() if reason else "",
    }


@dataclass
class ListingJudge:
    """Scores the chosen listing against the goal (outcome half).

    ``goal`` keys used: location (realized booked locale), user_instruction, checkin, checkout,
    adults, children, pets.
    """

    llm: LLMClient
    temperature: float = 0.0

    def evaluate(self, *, goal: dict, transcript: list[dict]) -> dict:
        prompt = RUBRIC.format(
            location=goal.get("location", "?"),
            user_instruction=goal.get("user_instruction") or "(not provided)",
            checkin=goal.get("checkin", "?"),
            checkout=goal.get("checkout", "?"),
            adults=goal.get("adults", 1),
            children=goal.get("children", 0),
            pets=goal.get("pets", 0),
            conversation_log=conversation_log(transcript),
            retrieved_listings=format_retrieved(retrieved_listings(transcript)),
        )
        out = self.llm.chat([{"role": "user", "content": prompt}], temperature=self.temperature)
        return parse_listing_output(out.content or "")
