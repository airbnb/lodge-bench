# Frozen releases

## `stays_v1`

Evaluation goals for the stays domain, over one shared synthetic catalog.

| File | Contents |
|---|---|
| `catalog.json` | 3,660 synthetic listings in 1,073 city-country pairs across 75 countries. Search runs over the whole catalog, which includes each goal's nine grounded listings (one target and eight distractors). |
| `tasks.json` | 300 goals: 100 `precise`, 100 `nearby` and 100 `broad`. The task schema is described in [`docs/CATALOG.md`](../../docs/CATALOG.md). |
| `stats.json` | Counts recomputed from the two files above. |
| `gazetteer.json` | Optional place lookup for the `find_places` tool: the catalog's localities with their administrative region, plus the anchor towns that goals start from. It is derived from the public gazetteer and, unlike the listing records, includes coordinates. |
| `SHA256SUMS` | Checksums for the files in this directory. |

### Validation

```bash
python -m lodge_bench.envs.stays.validate \
  --catalog data/releases/stays_v1/catalog.json \
  --tasks   data/releases/stays_v1/tasks.json
```

checks ids, referential integrity and that every target is available, fits the party and is
quotable. `tests/test_release_data.py` runs it, and also checks the counts and checksums.

### Limitations

- The goals come from two location slices (broad country coverage and well-known destinations) that
  draw from different country pools. Compare them per geographic scope rather than pooling them into
  one population estimate.
- Each task has exactly one target by construction. Real search often has several acceptable
  listings, so absolute scores are positions on this benchmark, not estimates of production quality.

### Provenance

Listings and goals are synthetic. No customer, host, listing, session or reservation data is used,
and listing ids are sequential synthetic keys (`synth_000001`, ...) that do not correspond to any Airbnb listing. Geography comes from the public `geonamescache` gazetteer (CC BY 4.0; see
[`NOTICE`](../../NOTICE)) and records carry city and country, never coordinates. Listing and goal
text is model-generated from structured attributes only, with prompts that forbid addresses,
coordinates, phone numbers, URLs, emails, personal names and named businesses. Attribute
distributions are hand-authored heuristics. Sensitive places (sanctioned or embargoed countries,
active armed conflict, contested territories and cities under a standing travel advisory) were
excluded at build time.
