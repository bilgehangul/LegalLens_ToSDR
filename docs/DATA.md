# Data

Everything is in `data/evaluation_set/`.

| File | Content |
|---|---|
| `services.json` | The 25 services, the random seed (42), and how they were drawn |
| `documents/<service>/*.txt` | The 73 documents as plain text, as the models read them |
| `document_sources.json` | For every document: its URL, where the text came from, and the fetch date |
| `gt_staleness.csv` | The 735 ToS;DR points: statement, grade, quoted sentence, and whether the quote is still in our copy of the document |
| `tosdr_point_evidence.jsonl` | The sentence each point quotes, as stored by ToS;DR |
| `test.parquet` | The same points in the format the pipeline reads |
| `draw_log.json`, `draw_order.json` | The record of the random draw of services |

## The reference points

- A ToS;DR point is one clause that a volunteer flagged, with a grade and usually a quoted sentence.
- Column `verdict` in `gt_staleness.csv` says whether the quote is still in the document:
  `PRESENT`, `PARTIAL`, `ABSENT`, or `NO QUOTE`.
- The 38 `ABSENT` points are excluded, because no model could find them. All scores use the
  remaining 697 points.

## The documents

- 40 documents were fetched from the services' websites. 33 use the text that ToS;DR stores.
- Lengths run from 251 to 19,551 tokens, with a median of 3,961.
- The documents belong to their publishers. They are included here only so that the runs can
  be checked and repeated.

## Not included, but public

- Fine-tuning used ToS;DR points of 318 other services and five public corpora (OPP-115,
  APP-350, CLAUDETTE, C3PA, PP-GDPR).
- Retrieval used the same corpora plus GoPPC-150.
- No evaluation service is used for fine-tuning or retrieval.

## Sources and licences

- The ToS;DR points and the stored text of 33 documents come from ToS;DR (https://tosdr.org).
  The raw ToS;DR dataset on Zenodo (DOI 10.5281/zenodo.15012282) is licensed under
  GPL-3.0-or-later. The ToS;DR material in this package is shared under the same licence.
- The other 40 documents were fetched from the services' websites. They belong to their
  publishers, and they are included only so that the runs can be checked and repeated.
- The auxiliary corpora named above keep their own licences and are not part of this package.
