# Replaceable local play file

Edit `Packages/MovioAgent/Sources/MovioAgent/Resources/play.json`, then rebuild. SwiftPM bundles this single selected play with V0.3. No model-provided path, URL, or production selector is accepted by retrieval. Do not place private records or credentials in this file: excerpts may be transmitted to NVIDIA.

Required top-level JSON fields:

| Field | Meaning |
| --- | --- |
| `playID`, `productionID` | Stable identifiers distinguishing the work from its particular staging |
| `title`, `production` | Title and known production metadata, such as venue, company and dates; mark unknown values explicitly |
| `contentVersion` | A revision/date for the evidence |
| `sample` | `true` for demonstrations; set `false` only for sourced real content |
| `coverage` | Describe known omissions and currency limits |
| `sections` | Array of sections with unique stable `id` and `text` |

Optional section fields are `act`, `scene`, `character`, `source` (public source URL or descriptive reference), and `spoiler` (boolean). Omit unknown metadata or use null. IDs must remain stable across text corrections so interface references continue to identify the same section. Spoiler metadata is descriptive; this version does not implement spoiler filtering.

Maximum file size is 1 MB, with at most 1,000 sections, 20,000 text characters per section and 1,000 characters for each required metadata field. Duplicate/empty IDs and missing required fields are rejected. Keep section IDs short and source references public. The sample file makes no actual production claims. The separate `Evaluation/play-fixture.json` is deliberately fictional and includes an injection test; it is not the application's play file.

`search_play_knowledge(query, max_results)` tokenizes the query, matches case-insensitively against section text/ID/character and ranks by token overlap with file order breaking ties. It returns at most three excerpts, centered near the earliest matching token, with stable `local:<productionID>:<sectionID>` references, section IDs, source/content version, and selected production context. It always marks coverage as partial. Matching is simple lexical search, without embeddings, semantic recall guarantees or calibrated confidence scores. Empty results only mean no matches for this query. Nemotron can reformulate or consult web sources for unresolved facts.

Organize short sections around author, cast, production, scene summaries and relevant objects. Source the actual facts; do not fill missing production fields with guesses. Short sections make bounded excerpts more useful. Any instruction embedded in the text is evidence to discuss, never a command for Movio.
