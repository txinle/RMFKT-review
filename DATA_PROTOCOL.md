# RMFKT Data Processing Protocol

This document specifies how the frozen RMFKT inputs were prepared and what the runner may read. The repository ships the development interface builder, not the raw-data cleaners, student records, or sealed test payloads.

## Sources and student splits

The frozen collection is `rmfkt`, with query format `rmfkt-query-1` and storage format `student-prefix-v1`. Each student and their entire history belong to one role. The split is 7:1:2 by student, and the original manifests define membership. The runner does not resplit the cohort: `--seed` controls the run, not the split. A split seed is not recorded in these manifests.

| Dataset | Source | Fit / validation / sealed test students |
| --- | --- | --- |
| EDA (`eda`) | Platform assessment and interaction exports | 112 / 16 / 32 |
| Eedi (`eedi`) | Publisher question and response records | 840 / 120 / 240 |
| EdNet-KT3 (`ednet_kt3`) | Publisher KT3 action logs and content tables | 840 / 120 / 240 |
| EdNet-KT4 (`ednet_kt4`) | Corresponding KT4 logs and the same content tables | 840 / 120 / 240 |

KT3 and KT4 are paired views of the same students and query targets. Keep their rosters and shared query keys aligned. Do not count them as two independent cohorts.

## Query groups and release rules

- **EDA:** The query is the assigned assessment item group, with a cutoff at the assessment start. Behavior becomes available at submission; a correctness event is released only at a verified grading time. A target can be scored retrospectively without making its answer eligible as evidence when the release time is unknown.
- **Eedi:** Group questions by student and recorded answer minute. Same-minute answers and confidence reports cannot be used within that query; recorded observations can enter later minutes. The timestamps do not establish when feedback reached the student. Missing confidence is masked, not replaced by a neutral rating.
- **EdNet:** A query corresponds to an encountered bundle with a cutoff at entry. Submitted responses become available at bundle submission; KT4 adds finer-grained action features while preserving the paired query and answer identities. An EdNet bundle is not treated as an exam.

Only events released **strictly before** the cutoff may enter the history. Candidate masks exclude earlier records tied to any current target item. Current or future labels cannot enter the history. Missing labels remain unscored, and multiple knowledge links do not duplicate a response label. The frozen package supplies the time gaps and visibility masks; training does not reconstruct them from raw timestamps.

## Fixed item features

EDA can supply frozen item text and knowledge-concept vectors. Eedi can supply OCR-text and image-description vectors from the original question images, and knowledge-concept vectors. These fixed features are bound to the item and concept rows in `graph.pt`; EdNet supplies item and concept links but no stem or concept-name vectors. This runner uses the public graph, not outcome-derived population profiles or retrospective student embeddings.

## Bundle and verification

Keep the collection `data/manifest.json` and the matching `data/<dataset>/manifest.json`, `graph.pt`, and `queries.zip` files. The dataset manifest binds source/compiler identities, roles, and graph and shard checksums. The bundled interface builder checks the original files and creates `rmfkt-interface-v1` from the fit and validation shards only. The loader checks that the interface matches the original bundle. Sealed test records are separate and are not required or opened by the documented development command.
