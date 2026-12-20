# LODGE-Bench Public Catalog

| Field | Value |
|---|---|
| Status | Stays v1 (synthetic) |
| Domain | Stays |
| Data class | Independently generated synthetic data |

## 1. Purpose

The LODGE-Bench catalog is the deterministic world visible through benchmark tools. It gives
the agent enough information to search, compare, quote, and book travel products while
keeping evaluation independent from live systems.

The catalog framework follows tau-bench's domain-local database pattern: each domain owns
its data loader, tools, tasks, and policy. LODGE-Bench adds machine-readable schemas.

## 2. Domain Scope

| Domain | Catalog records | Mutable records |
|---|---|---|
| Stays | Listings and availability | Reservations |

Each domain keeps its own data loader, tools, tasks, and policy, so a new domain can define its own
catalog contract without reusing the stays schema.

## 3. Stays Data Stores

The stays environment exposes four logical stores:

| Store | Mutability | Purpose |
|---|---|---|
| `listings` | Immutable during an episode | Stable listing identity and details |
| `availability` | Mutable when a reservation changes inventory | Date-level status and price |
| `users` | Mutable only for reviewed profile/payment scenarios | Synthetic traveler state |
| `reservations` | Mutable | Booking, modification, and cancellation outcomes |

For authoring, a listing may contain availability inline. The runtime loader may normalize
it into a separate `availability` store for efficient date-range search. The published
representation must remain deterministic and schema-versioned.

## 4. Listing Contract

The canonical machine-readable schema is
[`schemas/stays/listing.schema.json`](../schemas/stays/listing.schema.json).

### 4.1 `listing_id`

- Type: string.
- Example shape: `synth_000001` (the prefix `synth_` and a zero-padded sequence number).
- Scope: unique within one catalog release.
- Source: assigned for LODGE-Bench. The identifiers are synthetic and do not correspond to any Airbnb listing.
- Prohibited: internal ID, source ID, hash of a source ID, or crosswalk key.

The same `listing_id` is used by catalog records, search results, task targets, distractors,
tool arguments, and reservations.

### 4.2 `listing_details`

`listing_details` contains only agent-observable, synthetic attributes:

| Group | Fields | Notes |
|---|---|---|
| Presentation | `title`, `description` | Generated text; source similarity checks required |
| Geography | `location.location_id`, `location.city`, `location.country_code` | Broad public geography; no source address |
| Type | `property_type`, `room_type` | Controlled vocabularies |
| Capacity | `max_guests`, `bedrooms`, `beds`, `bathrooms` | Internally consistent numeric fields |
| Features | `amenities` | Controlled vocabulary |
| Quality | `rating`, `review_count` | Carried in the schema but currently stubbed (`rating: null`, `review_count: 0`) |

The MVP omits host identity, street address, precise source coordinates, listing URL,
source images, and review text. Generated media can be considered separately after content
rights and privacy review.

### 4.3 `availability`

Availability is keyed by a benchmark-calendar date. Each date contains:

- `status`: `available`, `unavailable`, or `blocked`;
- `min_nights`;
- optional `max_nights`; and
- generated `nightly_price`.

Search must require the full requested date range to be available and enforce stay limits.
Reservation creation changes relevant dates deterministically. Cancellation restores dates
only when the public policy allows it.

### 4.4 `pricing`

Pricing contains:

- `currency`;
- `cleaning_fee`;
- `service_fee_rate`; and
- `tax_rate`.

The quote tool is the authoritative calculator. Tools return an itemized quote so tasks can
check total-price reasoning and required disclosure.

### 4.5 `policies`

Listing policy fields reference public LODGE-Bench rules:

- `cancellation_policy_id`;
- `booking_method`: `instant` or `request`;
- `pets_allowed`;
- `smoking_allowed`; and
- `events_allowed`.

Policy definitions are benchmark-authored. They must not copy confidential operational
policies.

### 4.6 `metadata`

Metadata records:

- `catalog_version`;
- `schema_version`;
- `generator_version`; and
- `synthetic: true`.

Provenance details that could expose private systems must not appear in the public catalog.

## 5. Example Shape

This is a schema illustration, not a released catalog record:

```json
{
  "listing_id": "synth_000001",
  "listing_details": {
    "title": "Courtyard apartment near the museum district",
    "description": "A generated two-bedroom apartment with a quiet courtyard.",
    "location": {
      "location_id": "location_0000",
      "city": "Example City",
      "country_code": "US"
    },
    "property_type": "apartment",
    "room_type": "entire_place",
    "max_guests": 4,
    "bedrooms": 2,
    "beds": 2,
    "bathrooms": 1.5,
    "amenities": ["wifi", "kitchen", "washer"],
    "accessibility_features": [],
    "quality": {
      "rating": null,
      "review_count": 0
    }
  },
  "availability": {
    "2027-06-01": {
      "status": "available",
      "min_nights": 2,
      "nightly_price": 180
    }
  },
  "pricing": {
    "currency": "USD",
    "cleaning_fee": 55,
    "service_fee_rate": 0.12,
    "tax_rate": 0.09
  },
  "policies": {
    "cancellation_policy_id": "moderate_v1",
    "booking_method": "instant",
    "pets_allowed": false,
    "smoking_allowed": false,
    "events_allowed": false
  },
  "metadata": {
    "catalog_version": "stays-preview-1",
    "schema_version": "1.0.0",
    "generator_version": "tbd",
    "synthetic": true
  }
}
```

## 6. Stays Tool Surface

The initial tools are:

| Tool | Reads | Writes |
|---|---|---|
| `search_listings` | Listings, availability | None |
| `get_listing_details` | One listing | None |
| `check_availability` | Availability | None |
| `quote_reservation` | Listing, availability, pricing, policy | None |
| `create_reservation` | All stays stores | Reservation and availability |
| `get_reservation` | Reservation | None |
| `cancel_reservation` | Reservation, policy | Reservation and availability |

Search responses should be compact summaries. `get_listing_details` returns the complete
agent-visible listing record. Private evaluator metadata and task labels must never be
returned by tools.

## 7. Task Grounding

Each stays task records:

- `grounding`: `target_listing_id` and `distractor_listing_ids` — the gold target plus the
  hard-negative near-misses it competes against.
- `hidden_goal`: a free-text `instruction` (the guest's goal in natural language) plus the geographic
  difficulty axes:
  - `search_scope_type`: `precise` / `nearby` / `broad` — how far the searched anchor is from the
    booked city (`far` is still supported by the task format and judge but is deprecated and unused by current tasks);
  - `location_specificity`: `none` / `direction` / `locality` — how much locality information the
    instruction reveals (the information ladder; matched triples share geography);
  - `direction`, `searched_location` (the anchor), `party`, `dates`.
- `metadata`.

The `instruction` is authored to be complete on its own and is the **single source of truth for both
the user simulator and the judge** (scoring is instruction-only; structured hard/soft-constraint fields
are not used for scoring). Task construction verifies that the target uniquely satisfies the
contrastive goal against its distractors.

## 8. Catalog Validation

A release candidate must pass:

- JSON Schema validation;
- unique and referentially valid IDs;
- controlled-vocabulary validation;
- capacity and room-count consistency;
- availability and stay-limit consistency;
- deterministic quote calculations;
- target and distractor solvability checks;
- no source-derived identifiers or links; and
- the privacy and data-governance review required before any catalog is released.

## 9. Design decisions

Resolved in the v1 synthetic build:

- Availability is stored **inline** per listing.
- Amenities use a fixed controlled vocabulary; `accessibility_features` is not in the MVP.
- Property and room types use fixed controlled vocabularies.
- `rating` / `review_count` are carried but effectively unused (stubbed `null` / `0`).
- Geographic scope is computed from coordinates + admin1 region **at build time**; the published
  listing stores only `city` / `country_code` / `location_id` (no coordinates).
- Calendar dates are benchmark-fixed and budgets are quoted in USD.

Still open for the public release:

1. The final amenity / property / room-type vocabularies to publish.
2. Whether to publish coordinates for distance queries.
3. The exact cancellation-policy set and reservation-modification scope.
