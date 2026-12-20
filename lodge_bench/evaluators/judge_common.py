"""Shared primitives for the two LODGE-Bench judges (``listing_judge`` + ``geo_judge``).

Kept in one place so the listing judge and the geo judge stay small and single-purpose: the transcript
renderers turn a raw episode into the text each rubric shows, and the parse primitives read one output
line. No LLM, no rubric text here — just the plumbing both judges share.
"""

from __future__ import annotations

import json
import re


def axis(label: str, raw: str):
    """PASS / FAIL / None (N/A or missing) for a per-axis line."""
    m = re.search(rf"{label}:\s*(PASS|FAIL|N/?A)", raw, re.IGNORECASE)
    if not m:
        return None
    v = m.group(1).upper().replace("/", "")
    return v if v in ("PASS", "FAIL") else None


def graded(label: str, lo: int, hi: int, raw: str):
    """An int in [lo, hi] for a graded line, or None (N/A / missing / out of range)."""
    m = re.search(rf"{label}:\s*(\d+)", raw, re.IGNORECASE)
    if not m:
        return None
    n = int(m.group(1))
    return n if lo <= n <= hi else None


def conversation_log(transcript: list[dict]) -> str:
    """Turn-numbered guest/assistant transcript (text turns only; tools go to the retrieved table)."""
    lines, turn = [], 0
    for m in transcript:
        role, content = m.get("role"), m.get("content")
        if role == "user":
            turn += 1
            lines.append(f"Turn {turn}\n  Guest: {content or ''}")
        elif role == "assistant" and content:
            lines.append(f"  Assistant: {content}")
    return "\n".join(lines) or "  (empty)"


def _flatten_item(it: dict) -> dict:
    """Normalize one tool-result listing item to flat candidate fields. Handles both the flat
    search_listings / fetch_* shapes and the nested get_listing_details shape."""
    d = dict(it)
    det = it.get("listing_details")
    if isinstance(det, dict):
        loc = det.get("location") or {}
        quality = det.get("quality") or {}
        d.setdefault("title", det.get("title"))
        d.setdefault("city", loc.get("city"))
        d.setdefault("location_id", loc.get("location_id"))
        d.setdefault("country_code", loc.get("country_code"))
        d.setdefault("room_type", det.get("room_type"))
        d.setdefault("max_guests", det.get("max_guests"))
        d.setdefault("bedrooms", det.get("bedrooms"))
        d.setdefault("amenities", det.get("amenities"))
        d.setdefault("rating", quality.get("rating"))
    pricing = it.get("pricing")
    if isinstance(pricing, dict):
        d.setdefault("currency", pricing.get("currency"))
    return d


_RETRIEVED_FIELDS = (
    "title",
    "city",
    "location_id",
    "country_code",
    "room_type",
    "max_guests",
    "bedrooms",
    "nightly_price",
    "amenities",
    "rating",
)


def retrieved_listings(transcript: list[dict]) -> dict:
    """{listing_id: {actual attrs}} for every listing the agent retrieved via tool results.

    Tool results are ``role=tool`` messages whose ``content`` is the json.dumps'd payload (search ->
    list[dict], get_listing_details / fetch_* -> dict). Payloads for the same id are merged so search
    summaries and detail/field fetches fill each other's gaps — giving the judge each listing's
    ground-truth attributes rather than the assistant's (possibly inaccurate) conversation text.
    """
    out: dict = {}
    for m in transcript:
        if m.get("role") != "tool" or not m.get("content"):
            continue
        try:
            payload = json.loads(m["content"])
        except (ValueError, TypeError):
            continue
        for raw in payload if isinstance(payload, list) else [payload]:
            if not isinstance(raw, dict) or raw.get("listing_id") is None:
                continue
            it = _flatten_item(raw)
            rec = out.setdefault(str(raw["listing_id"]), {})
            for f in _RETRIEVED_FIELDS:
                if rec.get(f) in (None, "", []) and it.get(f) not in (None, "", []):
                    rec[f] = it[f]
    return out


def format_retrieved(retrieved: dict) -> str:
    if not retrieved:
        return "  (none retrieved)"
    lines = []
    for lid, r in retrieved.items():
        parts = []
        if r.get("title"):
            parts.append(str(r["title"]))
        loc = ", ".join(str(x) for x in (r.get("city"), r.get("country_code")) if x)
        if loc:
            parts.append(loc)
        if r.get("max_guests") is not None:
            parts.append(f"sleeps {r['max_guests']}")
        if r.get("bedrooms") is not None:
            parts.append(f"{r['bedrooms']}br")
        if r.get("nightly_price") is not None:
            parts.append(f"price {r['nightly_price']}")
        if r.get("room_type"):
            parts.append(str(r["room_type"]))
        if r.get("rating") is not None:
            parts.append(f"rating {r['rating']}")
        ams = r.get("amenities") or []
        if ams:
            parts.append("amenities: " + ", ".join(str(a) for a in ams[:8]))
        lines.append(f"  {lid}: " + " · ".join(parts))
    return "\n".join(lines)
