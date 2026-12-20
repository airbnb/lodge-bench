"""Reference agent — a function-calling loop over the frozen stays env.

Given an ``LLMClient`` and a StaysDB, the agent is offered a small tool set and books a stay that
matches the guest's request. Each ``act(user_message)`` runs the model, dispatches any tool calls to
the StaysDB-bound tools, and returns the model's text reply to the user.

Two tool sets, chosen by ``detail_mode`` (default ``"full"``):
  - ``"full"``: one ``get_listing_details`` that returns a listing's whole record (the default, and
    what the judge reads to score the chosen listing against ground truth).
  - ``"fine_grained"``: the per-field ``fetch_*`` tools instead, so tool-calling is gradable ("did it
    fetch the field the user actually asked about"). Kept for a tool-use comparison experiment.

A clean baseline, not a tuned agent: any agent can be swapped in by implementing the same ``act``
contract.
"""

from __future__ import annotations

import json

from ..envs.stays import tools as T
from ..envs.stays.db import StaysDB
from ..models.llm import LLMClient

# Mode-specific description of the listing-inspection tools, injected into the system prompt so it
# always matches the tools actually offered.
_DETAIL_TOOLS_DOC = {
    "full": (
        "- `get_listing_details`: fetch the full record for one listing by id — location, room "
        "type, capacity, bedrooms, nightly price, amenities, ratings, and policies. Call it before "
        "recommending or booking a listing to verify it fits."
    ),
    "fine_grained": (
        "- `fetch_location` / `fetch_num_guests` / `fetch_price` / `fetch_amenity`: fetch one field "
        "of a listing by id. Call the one that answers what you need to check before booking; there "
        "is no whole-record tool."
    ),
}

_GAZETTEER_DOC = (
    "- `find_places`: look up places. For a region, province or area name it returns the localities "
    "with listings inside it; for a town or city it returns the localities with listings within about "
    "60 km, nearest first. Use it to choose which locality to pass to `search_listings`."
)

SYSTEM_PROMPT_TEMPLATE = """## Role
You are a travel booking assistant. Help the guest find a stay from the catalog that matches their
request and, once they agree, book it. Prefer calling a tool over guessing.

## Tools
- `search_listings`: search the catalog for a destination locality (e.g., a city, town, or district) +
  date range + party, with optional filters (price cap, room type, required amenities, and booking
  policies: flexible_cancellation, instant_bookable, pets_allowed). Returns compact listing summaries.
{detail_tools}{extra_tools}
- `create_reservation`: book a listing for the dates + party once the guest agrees.
- `cancel_reservation`: cancel a reservation you made.

## Guidelines
- Search first. Only filter by attributes the guest actually stated — do not invent constraints.
- Resolve any date given without a year to its next future occurrence; never search dates in the past.
- Inspect a listing's details before you recommend or book it, to confirm it fits the request.
- If a search returns nothing, loosen one filter at a time and try again rather than giving up.
- Book with `create_reservation` as soon as the guest picks a listing or says to book it.
- Ask a brief clarifying question only when you genuinely need it; otherwise act.

## Conversation Style
- Keep replies concise and friendly. Surface the most relevant 2-3 options, not the whole list.
- Never narrate your mechanics (tools, searches, "behind the scenes"). Talk only about the stays.
- Gently guide the guest toward a booking decision."""


def build_system_prompt(detail_mode: str = "full", extra_tools: tuple[str, ...] = ()) -> str:
    """The reference agent's system prompt, with its Tools section matched to the tools offered."""
    if detail_mode not in _DETAIL_TOOLS_DOC:
        raise ValueError(f"unknown detail_mode {detail_mode!r}; known: {sorted(_DETAIL_TOOLS_DOC)}")
    extra = "\n" + _GAZETTEER_DOC if "gazetteer" in extra_tools else ""
    return SYSTEM_PROMPT_TEMPLATE.format(
        detail_tools=_DETAIL_TOOLS_DOC[detail_mode], extra_tools=extra
    )


def _fn(name, desc, props, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


def build_agent_tools(db: StaysDB, detail_mode: str = "full", extra_tools: tuple[str, ...] = ()):
    """Return (tools, schemas): the StaysDB-bound callables + their OpenAI function schemas.

    ``detail_mode="full"`` offers one whole-record ``get_listing_details`` (default);
    ``"fine_grained"`` offers the per-field ``fetch_*`` tools instead. Both share ``search_listings``
    and the reservation tools. ``extra_tools=("gazetteer",)`` adds ``find_places`` (needs the catalog's
    ``gazetteer.json``).
    """
    S = {"type": "string"}
    I = {"type": "integer"}
    lid = {"listing_id": S}

    # Advertise the catalog's actual filter vocab so the agent filters with canonical tokens under the
    # deterministic exact-match (e.g. "wifi", not "fast wifi"; "entire_place", not "entire home") —
    # otherwise a free-text guess never matches and the search returns empty. Derived from the catalog;
    # db=None (schema-only callers, e.g. a fine-tuning data formatter) falls back to a plain string.
    _amenities = (
        sorted({a for r in db.listings.values() for a in r["listing_details"]["amenities"]})
        if db
        else []
    )
    _room_types = (
        sorted({r["listing_details"]["room_type"] for r in db.listings.values()}) if db else []
    )
    amenity_item = {**S, "enum": _amenities} if _amenities else S
    room_type_schema = {**S, "enum": _room_types} if _room_types else S

    tools = {
        "search_listings": lambda **kw: T.search_listings(db, **kw),
        "create_reservation": lambda **kw: T.create_reservation(db, **kw),
        "cancel_reservation": lambda **kw: T.cancel_reservation(db, **kw),
    }
    schemas = [
        _fn(
            "search_listings",
            "Search available listings for a destination + date range + party, with optional "
            "filters. The catalog is organized by named localities (e.g., cities, towns, or "
            "districts); the city field expects one complete locality name and uses exact matching, "
            'so do not append directional or descriptive text (e.g. "X southeast" or "Y west '
            'coast"), as it returns no matches. Filter values for room_type and required_amenities '
            "must be from the "
            "enumerated catalog vocab. The policy filters are booleans: flexible_cancellation "
            "(cancellation is flexible), instant_bookable (book instantly, no host request), "
            "pets_allowed.",
            {
                "checkin": S,
                "checkout": S,
                "guests": I,
                "city": S,
                "max_price_per_night": {"type": "number"},
                "room_type": room_type_schema,
                "required_amenities": {"type": "array", "items": amenity_item},
                "flexible_cancellation": {"type": "boolean"},
                "instant_bookable": {"type": "boolean"},
                "pets_allowed": {"type": "boolean"},
            },
            ["checkin", "checkout", "city"],
        ),
    ]

    if detail_mode == "full":
        tools["get_listing_details"] = lambda **kw: T.get_listing_details(db, **kw)
        schemas.append(
            _fn(
                "get_listing_details",
                "Full record for one listing: location, room type, capacity, bedrooms, price, "
                "amenities, ratings, policies.",
                lid,
                ["listing_id"],
            )
        )
    elif detail_mode == "fine_grained":
        tools.update(
            {
                "fetch_location": lambda **kw: T.fetch_location(db, **kw),
                "fetch_num_guests": lambda **kw: T.fetch_num_guests(db, **kw),
                "fetch_price": lambda **kw: T.fetch_price(db, **kw),
                "fetch_amenity": lambda **kw: T.fetch_amenity(db, **kw),
            }
        )
        schemas += [
            _fn("fetch_location", "City/region/country of a listing.", lid, ["listing_id"]),
            _fn("fetch_num_guests", "Max guests a listing accommodates.", lid, ["listing_id"]),
            _fn("fetch_price", "Nightly price + currency of a listing.", lid, ["listing_id"]),
            _fn("fetch_amenity", "Amenity list of a listing.", lid, ["listing_id"]),
        ]
    else:
        raise ValueError(f"unknown detail_mode {detail_mode!r}; known: full, fine_grained")

    if "gazetteer" in extra_tools:
        if db is None or db.gazetteer is None:
            raise ValueError(
                "extra_tools includes 'gazetteer' but the catalog has no gazetteer.json"
            )
        tools["find_places"] = lambda **kw: db.gazetteer.find_places(**kw)
        schemas.append(
            _fn(
                "find_places",
                "Look up a place. A region, province or area name returns the localities with listings "
                "inside it; a town or city name returns the localities with listings within about 60 km, "
                "nearest first. Pass one of the returned localities as the city of search_listings.",
                {"place": S},
                ["place"],
            )
        )

    schemas += [
        _fn(
            "create_reservation",
            "Book a listing for the dates + party.",
            {"listing_id": S, "checkin": S, "checkout": S, "guests": I},
            ["listing_id", "checkin", "checkout"],
        ),
        _fn(
            "cancel_reservation", "Cancel a reservation.", {"reservation_id": S}, ["reservation_id"]
        ),
    ]
    return tools, schemas


class ReferenceAgent:
    def __init__(
        self,
        llm: LLMClient,
        tools: dict,
        schemas: list,
        max_tool_iters: int = 8,
        system_prompt: str | None = None,
    ):
        self.llm = llm
        self.tools = tools
        self.schemas = schemas
        self.max_tool_iters = max_tool_iters
        self.messages: list[dict] = [
            {"role": "system", "content": system_prompt or build_system_prompt("full")}
        ]

    def _dispatch(self, name: str, arguments: dict):
        fn = self.tools.get(name)
        if fn is None:
            return {"error": "unknown_tool", "name": name}
        try:
            return fn(**(arguments or {}))
        except Exception as e:  # noqa: BLE001 - surface tool errors to the model, don't crash
            return {"error": "tool_error", "name": name, "detail": str(e)}

    def act(self, user_message: str) -> str:
        """Advance one user turn: run the model, resolve tool calls, return its text reply."""
        self.messages.append({"role": "user", "content": user_message})
        for _ in range(self.max_tool_iters):
            res = self.llm.chat(self.messages, tools=self.schemas)
            if res.tool_calls:
                # Store in OpenAI wire format: these messages are replayed to the API next turn, and
                # it requires each tool call to have `type` + `function{name, arguments:<json str>}`.
                self.messages.append(
                    {
                        "role": "assistant",
                        "content": res.content,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments),
                                },
                            }
                            for tc in res.tool_calls
                        ],
                    }
                )
                for tc in res.tool_calls:
                    result = self._dispatch(tc.name, tc.arguments)
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": json.dumps(result, default=str),
                        }
                    )
                continue
            reply = res.content or ""
            self.messages.append({"role": "assistant", "content": reply})
            return reply
        return "(stopped: tool-iteration limit reached)"
