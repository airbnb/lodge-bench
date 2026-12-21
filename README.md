# LODGE-Bench

**A conversational travel-agent benchmark with grounded goals and controllable difficulty.**

Real travelers rarely arrive with a precise request. They say *"a quiet place somewhere in Tyrol for a
week in February"* or *"somewhere within an easy drive of Kyoto, with room to work"*, and the agent has
to work out the rest: infer what was left unsaid, turn a region into concrete localities, and commit to
one listing.

LODGE-Bench tests exactly that. A simulated traveler holds a **hidden goal** and reveals it a piece at a
time. The agent searches a shared catalog of synthetic listings through deterministic tools and books a
stay. Because every goal is built around one listing that uniquely fits it, **success is a fact of the
environment**: did the agent book the right listing? No judge has to decide.

## Why LODGE-Bench

- **Grounded goals.** Each task is generated around a known target listing and eight plausible
  alternatives that satisfy the goal only partially, so the correct outcome holds by construction rather
  than by later annotation.
- **Controllable difficulty.** Difficulty comes from composable *axes* that change one property of a task
  while the definition of success stays the same. A score difference is then attributable to that
  property, such as how far the search must travel or how vaguely the traveler speaks.
- **One booking, not a plan.** The agent must elicit the specification from the traveler and book a single
  listing from the whole catalog. The headline metric is binary and judge-independent. Graded listing fit
  and a search-process score sit alongside it.
- **Fully synthetic and open.** The catalog and goals contain no customer, host or listing data. The code
  and the release are licensed under Apache 2.0.

| | `stays_v1` |
|---|---|
| Tasks | 300 (100 `precise`, 100 `nearby`, 100 `broad`) |
| Catalog | 3,660 synthetic listings, 1,073 city-country pairs, 75 countries |
| Per task | 1 target + 8 alternatives, searched within the full catalog |
| Domain | Stays |

## How it works

```
CONSTRUCT   public gazetteer ─▶ geography ─▶ listing synthesis ─▶ contrastive goal ─▶ task
                                              (target + alternatives)   generation

EPISODE     user simulator ◀──▶ agent ──▶ deterministic tools ──▶ shared catalog ──▶ reservation
            (holds the goal,     (must infer      (search, inspect, reserve)
             reveals parts)       the goal)

EVALUATE    booking outcome (read from the environment) · listing judge · geographic judge
```

### The task

A task is a multi-turn conversation between a user simulator and the agent over a frozen environment. The
simulator is conditioned on a hidden goal that the agent never sees. It decomposes the goal into
sub-goals, opens with a partial description, and supplies more as the agent asks questions or surfaces
listings. The agent has to elicit a specification, not satisfy one it was handed.

An episode ends when the agent books, the simulator says it would book or abandons, the simulator stalls
for three consecutive turns, or the turn cap is reached. The outcome is the listing that was reserved, or
no booking.

### Construction

1. **Geographic grounding.** Localities and regions come from a public gazetteer. Each task's geographic
   configuration is computed from coordinates and administrative level, with no model labeling geography.
   Geographic units are allocated without replacement, so one task's listings never contaminate another
   task's search.
2. **Listing synthesis.** The target and its alternatives are sampled from predefined distributions over
   property type, capacity, amenities, price and booking policy. No alternative satisfies the complete
   goal.
3. **Contrastive goal generation.** The goal is generated *conditioned on* the contrastive set, so the
   target is an input to generation, not a label assigned afterwards.
4. **Validation.** `python -m lodge_bench.envs.stays.validate` checks ids, referential integrity, and
   that every target is available, fits the party and is quotable.

### Environment and tools

The environment is deterministic and offline. Search takes a concrete locality plus trip constraints, so
the agent has to turn geographic intent into specific places. The reference agent is given
`search_listings`, `get_listing_details` (or the per-field `fetch_location` / `fetch_num_guests` /
`fetch_price` / `fetch_amenity`), `create_reservation` and `cancel_reservation`. The environment also
provides `check_availability`, `quote_reservation` and `get_reservation`. Booking outcomes are read from
environment state. An optional `find_places` lookup is described under Optional controls.

### Metrics

Reported overall and per `geo_search_scope_type`.

| Kind | Metric | What it measures |
|---|---|---|
| Deterministic | `booked_target` | Ended the episode holding exactly one live reservation, on the target, for the goal's stay and party. **The primary metric.** |
| Deterministic | `booked_any` | Held at least one live reservation. Completion alone says little about success. |
| Deterministic, diagnostic | `booked_target_listing`, `booking_dates_match`, `booking_party_match` | Which part of `booked_target` failed: exactly one live reservation on the target (any dates or party), or that reservation's dates, or its party size. |
| Deterministic | `target_retrieved` | The environment ever returned the target to the agent. |
| Judged | `chosen_listing_fit` | How well the chosen listing fits the goal. The judge scores 1–5 (0 if nothing was chosen) and never sees which listing is the target. |
| Judged | `geo_search_scope_adaptation` | How well the search trajectory did the expansion or refinement the level required. The judge scores 0–2, and the score is defined even when nothing was booked. |
| Judged, diagnostic | `target_location_match`, `price_fit`, `soft_preference_fit`, `date_fit`, `guest_fit` | Per-aspect checks on the chosen listing. |

Judged scores are reported normalized to the range 0–1. Pass `tool_judge_llm` to add a graded `tool_call_success`. `has_tool_call` is always emitted.
`booked_target` is strict, so for broad scopes lead with `chosen_listing_fit`.

How `booked_target` reads the booking:

- Only reservations still `confirmed` at the end count; a booking the agent cancelled is not an outcome.
- Several live reservations count for `booked_any` (outcome `multiple_bookings`) but never for `booked_target`.
- Dates match on check-in month/day plus the number of nights (a stay across 29 February also matches when only that leap day changes the night count). The year is ignored because the guest never states one and the agent books the next occurrence.
- The party matches when `guests` equals adults plus children. `create_reservation` defaults `guests` to 1, so an agent that omits it fails the party check on any larger party.
- The episode ends the first time the agent finishes a turn holding a live booking, so a wrong booking is not corrected afterwards.

Results saved before this definition can be re-scored offline with `rescore_result`, which rebuilds the reservations from the transcript. `task_metrics` takes `reservations=`, `target_listing_id=` and `goal=` instead of a single reservation.

## Difficulty axes

Axes compose: every task has a value on each.

**GeoFlex: how the stated place relates to the target** (`geo_search_scope_type`). Each level demands a
different search operation rather than more of the same one.

| Level | The traveler names… | The agent must… |
|---|---|---|
| `precise` | the target locality: *"a quiet place in Klagenfurt"* | search there and stay there |
| `nearby` | an anchor; the target is in another locality nearby: *"within an easy drive of Hildesheim"* | decide to look beyond the anchor and name somewhere it was never told |
| `broad` | a region that contains the target: *"a week somewhere in Carinthia"* | refine the region into concrete localities and choose among them |

GeoFlex is balanced across levels rather than matched per task, because a target sits in one place and
cannot be restated at all three levels. The code also still supports a fourth, deprecated scope type,
`far`, which current tasks do not use.

**Vagueness: how explicitly the same goal is disclosed** (a run-level setting). `L1` has the traveler offer
a couple of concrete details early and reveal more as the conversation goes on. `L2` opens with an
underspecified description and supplies constraints mainly when the agent asks. The goal, target and
catalog are identical across levels, so the axis isolates elicitation from every other capability.

**Locality-cue ladder** (`location_specificity`): `none` (the core task) → `direction` (a compass cue) →
`locality` (the place named outright). The variants share geography, target and alternatives, and differ
only in what the agent is told. `stays_v1` contains the core `none` condition.

## Leaderboard

Eight agents on the 300-goal evaluation set (100 goals per geographic scope), with up to 20 turns per episode and three independent runs per goal. Scores are mean ± standard deviation across the three runs; episodes that error are excluded (at most 2 of 900 per cell). GPT-5 Mini is the user simulator and the judge in every condition. All results are from simulated episodes on the synthetic catalog. The best value in each column is bold.

**Booked Target is strict.** A task counts only if the agent ends the episode holding exactly one live reservation on the target listing, with the goal's check-in date, number of nights and party size. Booked Any is a percentage. Chosen Listing Fit is 0–5 and is 0 when no listing was clearly chosen, so its mean includes those zeros. Geographic Search Adaptation is 0–2. The code reports the two judged scores normalized to 0–1, so multiply them by 5 and by 2 to compare with these tables. The first seven agents' numbers are those of the revised paper. GPT-5.5 was evaluated afterwards with the same data, settings, simulator and judge.

### Overall (vagueness L1), ranked by Booked Target

| Rank | Agent | Booked Target (%) | Booked Any (%) | Chosen Listing Fit (0–5) | Geographic Search Adaptation (0–2) |
|---:|---|---:|---:|---:|---:|
| 1 | GPT-5 | **72.4 ± 1.0** | 93.8 ± 0.7 | **4.16 ± 0.03** | **1.76 ± 0.04** |
| 2 | GPT-5.5 | 72.2 ± 1.7 | 98.8 ± 0.2 | 4.14 ± 0.05 | 1.75 ± 0.03 |
| 3 | Qwen3.8-27B | 68.2 ± 2.1 | **99.0 ± 0.3** | 3.99 ± 0.08 | 1.57 ± 0.02 |
| 4 | GPT-5 Mini | 67.4 ± 1.8 | 94.3 ± 1.7 | 4.06 ± 0.01 | 1.67 ± 0.03 |
| 5 | Qwen3.6-35B-A3B | 66.0 ± 0.3 | 89.9 ± 2.8 | 3.92 ± 0.07 | 1.55 ± 0.02 |
| 6 | Qwen3.5-35B-A3B | 65.9 ± 1.1 | 90.4 ± 1.3 | 3.94 ± 0.02 | 1.59 ± 0.03 |
| 7 | Haiku 4.5 | 63.3 ± 2.2 | 97.4 ± 0.2 | 3.88 ± 0.07 | 1.59 ± 0.04 |
| 8 | GPT-4.1 Mini | 63.2 ± 1.8 | 90.4 ± 2.2 | 3.78 ± 0.08 | 1.58 ± 0.03 |

GPT-5 and GPT-5.5 are tied at the top at L1 (0.2 points apart, well inside run-to-run variation), and their lead over Qwen3.8-27B is narrow (about 4 points). The Qwen3.6 and Qwen3.5 rows are tied. Treat adjacent ranks as ties unless the gap is clearly larger than the standard deviations.

### Booked Target by geographic scope (vagueness L1)

| Agent | `precise` | `nearby` | `broad` |
|---|---:|---:|---:|
| GPT-5 | 86.3 ± 3.5 | **59.3 ± 3.2** | 71.7 ± 1.2 |
| GPT-5.5 | 90.3 ± 4.2 | 54.0 ± 2.7 | **72.3 ± 3.5** |
| Qwen3.8-27B | **92.3 ± 2.9** | 44.3 ± 4.0 | 68.0 ± 1.7 |
| GPT-5 Mini | 84.0 ± 4.0 | 49.3 ± 1.2 | 68.8 ± 1.8 |
| Qwen3.6-35B-A3B | 90.3 ± 1.5 | 42.7 ± 2.1 | 65.0 ± 1.0 |
| Qwen3.5-35B-A3B | 87.3 ± 4.0 | 46.3 ± 4.0 | 64.0 ± 1.0 |
| Haiku 4.5 | 89.0 ± 4.6 | 42.0 ± 2.6 | 59.0 ± 3.0 |
| GPT-4.1 Mini | 89.3 ± 1.5 | 41.0 ± 3.0 | 59.3 ± 1.2 |

Every agent scores lower on `nearby` than on `broad`, although a `broad` goal states strictly less about where the target is. `precise` is near ceiling.

### Vagueness: L1 against L2

| Agent | Booked Target L1 | Booked Target L2 | Fit L1 | Fit L2 | Geo L1 | Geo L2 |
|---|---:|---:|---:|---:|---:|---:|
| GPT-5 | **72.4 ± 1.0** | 55.7 ± 3.3 | **4.16 ± 0.03** | 3.95 ± 0.05 | **1.76 ± 0.04** | 1.74 ± 0.03 |
| GPT-5.5 | 72.2 ± 1.7 | **69.9 ± 2.0** | 4.14 ± 0.05 | **4.17 ± 0.08** | 1.75 ± 0.03 | **1.78 ± 0.01** |
| Qwen3.8-27B | 68.2 ± 2.1 | 67.1 ± 1.0 | 3.99 ± 0.08 | 3.97 ± 0.02 | 1.57 ± 0.02 | 1.58 ± 0.03 |
| GPT-5 Mini | 67.4 ± 1.8 | 58.6 ± 0.1 | 4.06 ± 0.01 | 3.92 ± 0.06 | 1.67 ± 0.03 | 1.70 ± 0.02 |
| Qwen3.6-35B-A3B | 66.0 ± 0.3 | 62.1 ± 1.3 | 3.92 ± 0.07 | 3.84 ± 0.09 | 1.55 ± 0.02 | 1.60 ± 0.04 |
| Qwen3.5-35B-A3B | 65.9 ± 1.1 | 54.1 ± 1.6 | 3.94 ± 0.02 | 3.87 ± 0.02 | 1.59 ± 0.03 | 1.61 ± 0.01 |
| Haiku 4.5 | 63.3 ± 2.2 | 57.2 ± 1.0 | 3.88 ± 0.07 | 3.85 ± 0.03 | 1.59 ± 0.04 | 1.62 ± 0.05 |
| GPT-4.1 Mini | 63.2 ± 1.8 | 54.1 ± 1.8 | 3.78 ± 0.08 | 3.54 ± 0.04 | 1.58 ± 0.03 | 1.51 ± 0.02 |

Fit is Chosen Listing Fit and Geo is Geographic Search Adaptation. The L1 ordering does not survive at L2: GPT-5.5 leads there, followed by Qwen3.8-27B, and GPT-5 falls to sixth. The L2 order also depends on which model plays the guest, so compare L2 scores only between runs that use the same simulator.

### Adding a result

Run the full 300 goals three times at each vagueness level with the default settings, aggregate with `lodge_bench.aggregate.aggregate`, and report the simulator and judge models alongside the scores. Results from a different simulator, turn cap or termination rule are not comparable with the tables above.

## Quickstart

Run the offline tests (no API key needed):

```bash
pytest tests/
```

Validate the release:

```bash
python -m lodge_bench.envs.stays.validate \
  --catalog data/releases/stays_v1/catalog.json \
  --tasks data/releases/stays_v1/tasks.json
```

Run the benchmark. `catalog_dir` is a directory containing `catalog.json` and `tasks.json`, such as
`data/releases/stays_v1`. The agent, the simulated traveler and the judge are each an `LLMClient`; the
reference adapter reads `OPENAI_API_KEY` and `OPENAI_BASE_URL` from the environment, or takes `api_key=` /
`base_url=`:

```python
from lodge_bench.models.openai_client import OpenAIClient
from lodge_bench.run import run_catalog

llm = OpenAIClient(model="<model-name>")
results = run_catalog(
    "data/releases/stays_v1",
    agent_llm=llm,
    user_llm=llm,
    judge_llm=llm,
    per_scope={"precise": 10, "nearby": 10, "broad": 10},  # tasks to sample per scope type
    vagueness_level="L1",
    max_workers=4,
)
```

To use another provider, implement `lodge_bench.models.llm.LLMClient`, a single `chat(messages, tools,
temperature)` method that returns a `ChatResult`. To evaluate your own agent, swap it in through the same
contract as `lodge_bench/agents/reference_agent.py`. To score one task directly, build a `StaysDB` and call
`lodge_bench.run.evaluate_task`.

`run_catalog` runs the core condition, where the locality is hidden from the traveler. To include the
direction and locality variants of the ladder, choose tasks with
`select_tasks(..., direction="paired" | "ladder")` and score them with `evaluate_task`.

## Optional controls

These isolate one capability at a time. None changes the default run.

- **Termination.** `stall_turns` (default 3) and `book_grace_turns` (default 0) on `evaluate_task`, `run_task` and `run_catalog` set how long the simulator may go without a productive intent and how many extra turns follow the guest's decision to book.
- **Place lookup.** `extra_tools=("gazetteer",)` adds a `find_places` tool that lists the catalog localities inside a named region or near a named town. It reads `gazetteer.json` from the release directory and never returns a locality without listings or reveals the target.
- **Episode mode.** `episode_mode="single_shot"` gives the agent the complete goal in its first message, with no simulator. `episode_mode="recall"` shows the model the goal with no tools and asks it to list the localities it would search.
- **Aggregation.** `lodge_bench.aggregate.aggregate` computes the means and standard deviations across runs the way the tables above are computed.

## Repository layout

| Path | What |
|---|---|
| `lodge_bench/envs/stays/` | The deterministic stays environment: `StaysDB`, the tools, the task schema and `validate`. |
| `lodge_bench/agents/` | `reference_agent.py`, a function-calling loop with a structured system prompt. |
| `lodge_bench/evaluators/` | The user simulator (`UserSimulator`, `run_episode`), the judges (`Judge` over `ListingJudge` and `GeoJudge`, plus `ToolCallJudge`) and `metrics`. |
| `lodge_bench/models/` | The provider-agnostic `LLMClient` protocol and a reference adapter for OpenAI-compatible endpoints. |
| `lodge_bench/run.py` | `evaluate_task`, `run_catalog`, `select_tasks`, `judge_transcript`. |
| `data/releases/` | Frozen synthetic releases. See [`data/releases/README.md`](data/releases/README.md) for contents, limitations and provenance. |
| `schemas/` | Machine-readable contracts such as `schemas/stays/listing.schema.json`. |
| `docs/` | The [catalog and stays schema](docs/CATALOG.md). |
| `tests/` | Offline unit tests (no LLM, no network). |

## The synthetic catalog

The catalog is **synthetic by construction**, with no real `listing_id` and no host-written text. Cities
come from a public gazetteer. Listing text is model-written from structured attributes only. The
geographic scope of each task is recomputed from coordinates and administrative region, never labeled by
a model. Listing records carry a city and a country, never coordinates. The optional `gazetteer.json`
lookup includes public coordinates for localities. Sensitive places (sanctioned or embargoed countries,
active armed conflict, contested territories, standing travel advisories) are excluded.

## Limitations

- Each task has exactly one target by construction. Real search often has several acceptable listings, so
  scores are positions on this benchmark, not estimates of production quality.
- The release draws on two location slices (broad country coverage and well-known destinations) with
  different country pools. Compare them per geographic scope rather than pooling them into one estimate.
- Search works at locality level by design. The agent must commit to a place, which is the decision being
  measured, and that also restricts how a region can be explored.
- The traveler is one fixed persona, so conversational style is held constant instead of varied.
- Only the stays domain is implemented.

## License

The code and the released data are licensed under the [Apache License, Version 2.0](LICENSE).
Third-party attributions are in [NOTICE](NOTICE).
