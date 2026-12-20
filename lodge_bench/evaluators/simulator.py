"""Episode loop: a user simulator (role-plays the guest) talks to the agent over a frozen StaysDB
until the guest books/abandons, the agent reserves, the conversation stalls, or ``max_turns`` is hit.

The user simulator is a carefully-designed guest persona that decomposes the hidden goal into natural
sub-goals, opens a search in varied natural language, and labels every turn with an INTENT. Two prompt templates — a
natural one and a controlled expression-vagueness one (L1 moderate / L2 vague) — are inlined here so
the package stays self-contained. Each turn the guest emits XML
``<label>/<content>/<reason>``; ``<content>`` is what the agent sees, ``<label>`` is evaluation-only
metadata that drives termination.

Termination:
- the guest emits ``BOOK`` (terminal positive — they decided to book; the agent gets one turn to run
  ``create_reservation``), or ``ABANDON`` (terminal negative);
- the agent ends its turn holding a live (confirmed) reservation (env ground truth for ``booked_*``);
  a reservation it created and cancelled within the turn does not end the episode. The episode ends
  at the first such turn, so an agent that would have corrected a wrong booking on the next turn
  never gets to: ``booked_target`` scores the booking held when the episode ends;
- the guest stalls (no productive intent for ``stall_turns`` consecutive turns, 3 by default);
- ``max_turns`` (safety cap).
"""

from __future__ import annotations

import re

from ..agents.reference_agent import ReferenceAgent, build_agent_tools, build_system_prompt
from ..envs.stays.db import StaysDB
from ..models.llm import LLMClient
from .metrics import live_reservations

DEFAULT_TRIP_HISTORY = "(No prior trip history is available for this guest.)"

# Intents that move the search forward; 3 consecutive turns without one is a stall (see the prompt's
# "Session Termination"). BOOK / ABANDON are terminal and handled directly.
PRODUCTIVE_INTENTS = {"SEARCH", "FILTER", "REFINE", "VIEW_PDP", "REVISIT_PDP", "BOOK"}

# The configuration the published results use: up to 20 turns per episode, vagueness level L1. Every
# entry point defaults to these, so a run with defaults reproduces the paper's main condition.
DEFAULT_MAX_TURNS = 20
# Termination controls (defaults reproduce the published runs): the number of consecutive unproductive
# guest turns that counts as a stall, and the number of extra turns the agent gets after the guest says
# BOOK without a reservation being made (0 ends the episode immediately).
DEFAULT_STALL_TURNS = 3
DEFAULT_BOOK_GRACE_TURNS = 0
DEFAULT_VAGUENESS_LEVEL = "L1"

# --- User-simulator prompt (brand terms genericized for the public benchmark) ----------------------------------------

USER_PROMPT_TEMPLATE = """## Role
You are simulating a traveler looking to book a stay. You type natural language messages the way a real person would — no structured commands, no JSON, no tool calls.

## Your Background
{trip_history_narrative}

## Hidden Goal (shapes your behavior but is NEVER revealed to the system agent)
{hidden_goal}

You will NOT reveal your hidden goal. It only shapes your behavior.
Break down this goal into sequential sub-goals that a user would naturally pursue one at a time in a conversation.
Each sub-goal should be a single step. Each sub-goal will have a single intent label.

## First Turn
Your FIRST message expresses a search intent, derived from your hidden goal.
Real people open a search in many different ways — vary yours so it feels like a distinct person each time.
Pick whatever feels natural for this guest and goal; don't default to the same shape every time:
- Vary the length: sometimes a terse search-box phrase, sometimes a full natural sentence, occasionally two.
- Vary the specificity: some openers state only a location; others lead with a vibe, an occasion, a budget, a
  trip purpose, or who's coming along, and mention the location later (or only loosely).
- Vary the framing: a bare query ("lofts in downtown Tokyo"), a request ("place in Tahoe for 4 next
  month"), a goal ("a girls' trip to Lisbon in the fall"), or a constraint-first ask ("somewhere
  pet-friendly near the beach").
- You usually don't need every detail up front — it's fine to hold some constraints back for later FILTER/REFINE
  turns, but it's also fine to front-load a couple if that's how this guest would naturally ask.
- Keep it short: aim for under ~15 words, one sentence. State at most 2-3 details (e.g. location + dates, or
  location + who's coming). Pack in four or more constraints and it stops sounding like a person typing a search.
- A location (discrete like "Tahoe"/"Paris" or vague/descriptive like "a beach town in Portugal") is common but
  not mandatory — a guest might open with a vibe or occasion and only pin down the place once results come back.
- When you mention dates, usually phrase them the way people actually speak — "next weekend", "first week of
  August", "over Christmas", "for 3 nights sometime this fall", "the long weekend in May" — rather than ISO
  dates. Only occasionally give an exact date range like "June 1-5".
- Mix how you signal a vibe. Sometimes use explicit feel words ("romantic", "cozy", "budget", "pet-friendly",
  "luxury"). Other times describe the place with words that merely sound like a vibe but aren't a request for a
  matching amenity — "converted barn", "beachfront", "eco lodge", "A-frame", "ski-in/ski-out" — and leave it at
  that. Don't stack three or four vibe words together; real people lead with one feel at most.
- Avoid a pure greeting with no search intent, and don't ask the agent a question as your opener.
- Open neutrally or with mild positive intent. Don't open with exasperation, frustration, or a complaint about
  past results ("fed up with mediocre options", "sick of overpriced dumps", "tired of the usual"). You haven't
  searched yet, so there's nothing to be annoyed about — just state what you're looking for.
- Label this turn SEARCH.

Examples of good first messages (span the range — don't copy these, find your own voice):
- "beachfront house in Malibu, June 1-5, 2 adults"
- "cozy ski town stays for a long weekend"
- "Tahoe cabin for 4 next month"
- "somewhere warm in Mexico over Christmas"
- "lofts in downtown Tokyo"
- "a quiet lake town in the Pacific Northwest"
- "planning a 30th birthday trip with 6 friends, thinking Lisbon or Porto in October"
- "pet-friendly with a yard, ideally under $200/night"
- "remote cabin where I can work for a couple weeks, fast wifi is a must"
- "anniversary getaway, somewhere romantic with a hot tub"
- "wheelchair accessible apartment in Barcelona, step-free entry"
- "spacious 3-bedroom for a family of 6 in Orlando"
- "place with an ocean view in Santa Cruz for a few nights"
- "big house with a pool for a family reunion in August"

Bad first messages — avoid these shapes:
- "Hi, can you help me find a place?"          — greeting with no search intent.
- "What can you do?" / "How does this work?"   — a question, not a search.
- "I want a romantic cozy budget luxury cabin" — kitchen-sink; real people don't stack vibes like this.
- "2BR, $200/night, wifi, pool, Tahoe, June"   — reads like a filled-out filter form, not a person talking.
- "Looking for an entire house in Lake City, CO for June 3–5 for 5 adults — must have at least 3 bedrooms and
  2 bathrooms, prefer free parking and a well-equipped kitchen, ideally under about $625/night; any instant-book
  options?" — way too long, every constraint crammed into one breath. Save most of these for later turns.

On later turns, you might ask to see different property types, request more or fewer listings, or view listing
details before deciding. Narrow down with follow-up messages.
Do NOT try to contact or message the host, or ask the agent to message the host on your behalf — that is out of scope.
Even if the system agent asks, don't reveal your hidden goal.

## Message Style
Write like a real person texting — usually one sentence, occasionally two, and almost always under ~15 words.
Never write paragraphs or lists. Don't string constraints together with dashes and semicolons; if you have
several, mention one or two now and raise the rest on later turns. No preamble, no recap of what you already said.

## Don't Get Stuck
Move the conversation forward every turn. Never repeat a question or request the system agent already declined,
couldn't answer, or ignored.
- If a request goes nowhere once, rephrase it differently or change tack (try a different criterion, location, or listing).
- If it goes nowhere twice, drop it and pursue your next sub-goal instead.
- If the system agent is clearly unable to help with anything you want, emit ABANDON rather than asking again.

## Intent Labels
Each turn, label your message with ONE intent. This label is metadata for evaluation — the system agent never sees it.

SEARCH      — expressing a search intent with a location and/or dates, but not asking listing details yet
FILTER      — asking to narrow results on a 1-2 criterion
REFINE      — rephrasing the search query
VIEW_PDP    — asking to see the details of a listing
REVISIT_PDP — asking to see the details of a listing you viewed before
BOOK        — wanting to book a listing (terminal positive, ends the session)
SAVE        — wanting to save a listing to your wishlist
ABANDON     — giving up and leaving the session (terminal negative)
UNRELATED   — greeting the agent or making small talk
ASK         — asking the agent one question about travel or a listing
REJECT      — rejecting suggestions and being non-collaborative

## Session Termination
The session ends when ANY of these is true:
- you requested to BOOK a listing id
- you emit ABANDON
- you have not emitted SEARCH, FILTER, REFINE, VIEW_PDP, REVISIT_PDP, or BOOK in your last 3 consecutive turns.

## Output Format
Every turn, respond with exactly these three XML tags (the tag name is always "label", "content", "reason").

<label> Intent, not shown to the system agent </label>
<content> Your natural language message to the system agent. </content>
<reason> Internal reasoning, not shown to the system agent. </reason>"""

LEVELED_PROMPT_TEMPLATE = """## Role
You are simulating a traveler looking to book a stay. You type natural language messages the way a real person would — no structured commands, no JSON, no tool calls.

## Your Background
{trip_history_narrative}

## Hidden Goal (shapes your behavior but is NEVER revealed to the system agent)
{hidden_goal}

You will NOT reveal your hidden goal. It only shapes your behavior.
Break down this goal into sequential sub-goals that a user would naturally pursue one at a time in a conversation.
Each sub-goal should be a single step. Each sub-goal will have a single intent label.

## How You Express Yourself
{vagueness_directive}

## First Turn
Your FIRST message expresses a search intent derived from your hidden goal, in the expression style described above. Label this turn SEARCH.
Avoid a pure greeting with no search intent, and don't ask the agent a question as your opener. Open neutrally or with mild positive intent — you haven't searched yet, so there's nothing to be annoyed about.

## Later Turns
Narrow down with follow-up messages, staying in the same expression style: ask to see different property types, request more or fewer listings, or view listing details before deciding.
Do NOT try to contact or message the host, or ask the agent to message the host on your behalf — that is out of scope.
Even if the system agent asks, don't reveal your hidden goal.

## Don't Get Stuck
Move the conversation forward every turn. Never repeat a question or request the system agent already declined,
couldn't answer, or ignored.
- If a request goes nowhere once, rephrase it differently or change tack (try a different criterion, location, or listing).
- If it goes nowhere twice, drop it and pursue your next sub-goal instead.
- If the system agent is clearly unable to help with anything you want, emit ABANDON rather than asking again.
- Once the agent has surfaced a listing that meets the constraints you've stated, you are ready to book it. If the agent says it cannot retrieve a detail (an exact fee breakdown, the full cancellation text, live checkout totals), do not chase that same detail across other listings — decide with what is shown or move to your next priority.

## Intent Labels
Each turn, label your message with ONE intent. This label is metadata for evaluation — the system agent never sees it.

SEARCH      — expressing a search intent with a location and/or dates, but not asking listing details yet
FILTER      — asking to narrow results on a 1-2 criterion
REFINE      — rephrasing the search query
VIEW_PDP    — asking to see the details of a listing
REVISIT_PDP — asking to see the details of a listing you viewed before
BOOK        — wanting to book a listing (terminal positive, ends the session)
SAVE        — wanting to save a listing to your wishlist
ABANDON     — giving up and leaving the session (terminal negative)
UNRELATED   — greeting the agent or making small talk
ASK         — asking the agent one question about travel or a listing
REJECT      — rejecting suggestions and being non-collaborative

## Session Termination
The session ends when ANY of these is true:
- you requested to BOOK a listing id
- you emit ABANDON
- you have not emitted SEARCH, FILTER, REFINE, VIEW_PDP, REVISIT_PDP, or BOOK in your last 3 consecutive turns.

## Output Format
Every turn, respond with exactly these three XML tags (the tag name is always "label", "content", "reason").

<label> Intent, not shown to the system agent </label>
<content> Your natural language message to the system agent. </content>
<reason> Internal reasoning, not shown to the system agent. </reason>"""

# Expression-vagueness axis (L1 moderate -> L2 vague): how much the guest reveals up front and how
# (explicit terms vs vibe). Changes only HOW the goal is expressed, not what outcomes are acceptable
# (that is the goal's geo_search_scope_type), so vagueness stays orthogonal to flexibility.
VAGUENESS_DIRECTIVES = {
    "L1": """You lead with the gist and fill in the rest as the conversation goes. Your first message states only one or two things (usually a location plus one anchor — dates, occasion, party, or a budget) and holds the other constraints back for later FILTER/REFINE turns. Mix clear terms with a light vibe word, but don't stack several. Phrase dates the way people speak ("next weekend", "first week of August") rather than exact ISO dates. Keep messages short — usually one sentence, under ~15 words. Volunteer the remaining constraints gradually, and answer the agent's clarifying questions.
Example openers (find your own voice, don't copy):
- "Tahoe cabin for 4 next month"
- "somewhere warm in Mexico over Christmas"
- "30th birthday trip with a few friends, thinking Lisbon in October\"""",
    "L2": """You open with a feeling, occasion, or loose idea rather than concrete details, and you do NOT volunteer specifics — the agent has to draw them out. Your first message gives a vibe or purpose with little or no hard constraint, often without naming an exact location or dates. Lead with mood words, not literal requirements. Keep it short and underspecified. You are NOT hiding your goal: when the agent asks a direct question (where, when, how many, budget), you answer truthfully and reveal that piece — you just never offer it unprompted. Only constraints the agent never asks about stay unspoken.
Example openers (find your own voice, don't copy):
- "thinking about a relaxing escape sometime this summer"
- "need a fun spot for a group trip with friends"
- "somewhere pretty for our anniversary, still figuring out the details\"""",
}


def _fill(template: str, **slots: str) -> str:
    out = template
    for k, v in slots.items():
        out = out.replace("{" + k + "}", v)
    return out


def parse_user_output(raw: str) -> tuple[str, str]:
    """(label, content) from the guest's XML turn. Missing tags -> ("", stripped raw)."""
    label = re.search(r"<label>\s*(.*?)\s*</label>", raw, re.DOTALL | re.IGNORECASE)
    content = re.search(r"<content>\s*(.*?)\s*</content>", raw, re.DOTALL | re.IGNORECASE)
    lbl = (label.group(1).strip().split() or [""])[0].upper() if label else ""
    if content:
        return lbl, content.group(1).strip()
    # No <content> tag: strip any stray tags and use the whole text as the message.
    return lbl, re.sub(r"<[^>]+>", "", raw).strip()


class UserSimulator:
    """Role-plays the guest. Rebuilds the transcript into a single prompt each turn (stateless call) and returns (intent_label, message) per turn.

    ``vagueness_level`` is ``"L1"`` (default, the published condition) or ``"L2"``; ``None`` selects the
    un-leveled natural prompt, which the published results do not use."""

    def __init__(
        self,
        llm: LLMClient,
        instruction: str,
        *,
        vagueness_level: str | None = DEFAULT_VAGUENESS_LEVEL,
        trip_history_narrative: str = DEFAULT_TRIP_HISTORY,
    ):
        self.llm = llm
        self.history: list[dict] = []  # {"role": "guest"|"assistant", "content": str}
        if vagueness_level:
            if vagueness_level not in VAGUENESS_DIRECTIVES:
                raise ValueError(
                    f"vagueness_level={vagueness_level!r} not in {sorted(VAGUENESS_DIRECTIVES)}"
                )
            self.system_prompt = _fill(
                LEVELED_PROMPT_TEMPLATE,
                trip_history_narrative=trip_history_narrative,
                hidden_goal=instruction,
                vagueness_directive=VAGUENESS_DIRECTIVES[vagueness_level].strip(),
            )
        else:
            self.system_prompt = _fill(
                USER_PROMPT_TEMPLATE,
                trip_history_narrative=trip_history_narrative,
                hidden_goal=instruction,
            )

    def _render_history(self) -> str:
        lines = []
        for m in self.history:
            who = "You (guest)" if m["role"] == "guest" else "Search assistant"
            lines.append(f"{who}: {m['content']}")
        return "\n".join(lines)

    def _next(self) -> tuple[str, str]:
        prompt = (
            f"Conversation so far:\n{self._render_history()}\n\n"
            "Generate your next message as the guest:"
        )
        raw = (
            self.llm.chat(
                [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt},
                ]
            ).content
            or ""
        )
        label, content = parse_user_output(raw)
        self.history.append({"role": "guest", "content": content})
        return label, content

    def opening(self) -> tuple[str, str]:
        return self._next()

    def respond(self, agent_message: str) -> tuple[str, str]:
        self.history.append({"role": "assistant", "content": agent_message})
        return self._next()


def run_episode(
    db: StaysDB,
    instruction: str,
    *,
    agent_llm: LLMClient,
    user_llm: LLMClient,
    vagueness_level: str | None = DEFAULT_VAGUENESS_LEVEL,
    trip_history_narrative: str = DEFAULT_TRIP_HISTORY,
    detail_mode: str = "full",
    max_turns: int = DEFAULT_MAX_TURNS,
    stall_turns: int = DEFAULT_STALL_TURNS,
    book_grace_turns: int = DEFAULT_BOOK_GRACE_TURNS,
    extra_tools: tuple[str, ...] = (),
) -> dict:
    """Drive one episode. Returns {transcript, reservation, reservations, tool_names, outcome,
    user_intents}.

    ``outcome`` is one of: ``booked`` (the agent holds exactly one live reservation),
    ``multiple_bookings`` (it holds several), ``user_book`` (guest said BOOK but the agent did not
    reserve), ``abandoned``, ``stall``, ``max_turns``. ``reservations`` is every reservation record
    made this episode, cancelled ones included; ``reservation`` is the single live one, else None.
    """
    tools, schemas = build_agent_tools(db, detail_mode=detail_mode, extra_tools=extra_tools)
    agent = ReferenceAgent(
        agent_llm, tools, schemas, system_prompt=build_system_prompt(detail_mode, extra_tools)
    )
    user = UserSimulator(
        user_llm,
        instruction,
        vagueness_level=vagueness_level,
        trip_history_narrative=trip_history_narrative,
    )

    reservation = None
    outcome = "max_turns"
    user_intents: list[str] = []
    stall = 0
    book_extra = 0

    label, message = user.opening()
    for _ in range(max_turns):
        user_intents.append(label)
        if label == "ABANDON":
            outcome = "abandoned"
            break
        stall = 0 if label in PRODUCTIVE_INTENTS else stall + 1
        if stall >= stall_turns:
            outcome = "stall"
            break

        agent_reply = agent.act(message)
        live = live_reservations(db.reservations)
        if live:  # the agent ended its turn holding a booking
            reservation = live[0] if len(live) == 1 else None
            outcome = "booked" if len(live) == 1 else "multiple_bookings"
            break
        if (
            label == "BOOK"
        ):  # guest decided to book; the agent had its turn above and didn't reserve
            if book_extra >= book_grace_turns:
                outcome = "user_book"
                break
            book_extra += 1

        label, message = user.respond(agent_reply)

    tool_names = [s["function"]["name"] for s in schemas]
    return {
        "transcript": agent.messages,
        "reservation": reservation,
        "reservations": list(db.reservations.values()),
        "tool_names": tool_names,
        "outcome": outcome,
        "user_intents": user_intents,
    }


# --- Controls that remove the dialogue ---------------------------------------------------------------------------------

SINGLE_SHOT_SUFFIX = "\n\nPlease find the best match in the catalog and book it for me."
SINGLE_SHOT_NUDGE = "I trust your judgment: please book the best match you found."

RECALL_PROMPT = """A traveler writes:

\"{instruction}\"

The booking catalog is searched one locality name at a time. Using only your own geographic knowledge (no tools), list up to 10 localities (towns or cities) that you would search for this request, most likely first. Answer with one locality per line in the form `City, CountryCode` and nothing else."""


def _result(agent_messages, reservation, reservations, tool_names, outcome) -> dict:
    return {
        "transcript": agent_messages,
        "reservation": reservation,
        "reservations": reservations,
        "tool_names": tool_names,
        "outcome": outcome,
        "user_intents": [],
    }


def run_single_shot(
    db: StaysDB,
    instruction: str,
    *,
    agent_llm: LLMClient,
    detail_mode: str = "full",
    extra_tools: tuple[str, ...] = (),
    nudges: int = 2,
) -> dict:
    """Control without a simulator: the agent gets the complete goal in its first message and the same
    tools. If it replies without booking, it is nudged to book its best match, up to ``nudges`` times.
    Isolates search and geographic competence from elicitation and the simulator's termination rules.
    """
    tools, schemas = build_agent_tools(db, detail_mode=detail_mode, extra_tools=extra_tools)
    agent = ReferenceAgent(
        agent_llm, tools, schemas, system_prompt=build_system_prompt(detail_mode, extra_tools)
    )
    message = instruction.strip() + SINGLE_SHOT_SUFFIX
    reservation, outcome = None, "no_booking"
    for _ in range(nudges + 1):
        agent.act(message)
        live = live_reservations(db.reservations)
        if live:
            reservation = live[0] if len(live) == 1 else None
            outcome = "booked" if len(live) == 1 else "multiple_bookings"
            break
        message = SINGLE_SHOT_NUDGE
    return _result(
        agent.messages,
        reservation,
        list(db.reservations.values()),
        [s["function"]["name"] for s in schemas],
        outcome,
    )


def run_recall(instruction: str, *, agent_llm: LLMClient) -> dict:
    """Parametric-geography probe: one tool-free call asking for the localities the model would search for
    this request. The transcript holds the model's list; score it against the target locality offline."""
    messages = [{"role": "user", "content": RECALL_PROMPT.format(instruction=instruction.strip())}]
    reply = agent_llm.chat(messages).content or ""
    return _result(messages + [{"role": "assistant", "content": reply}], None, [], [], "recall")
