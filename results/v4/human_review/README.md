# Hand check of the matcher

One author reviewed the matcher's output for two runs of Gemma-4 31B.

| Set | Run | Cards |
|---|---|---|
| A, matches | `v4_31b-ft-tosdr_1113_1719` (fine-tuned on ToS;DR) | 383 |
| B, matches | `v4_31b-zs_1113_0113` (zero-shot) | 254 |
| A, missed | 60 unmatched points sampled at random (seed 20261114) | 60 |
| B, missed | 60 unmatched points sampled at random (seed 20261114) | 60 |

## Files

| File | Content |
|---|---|
| `set_*_matches.html`, `set_*_missed.html` | The review cards. Open in a browser; no network needed. |
| `exports/set_*.json` | The decision and note for every card |
| `KEY.json` | Which run is behind each set |
| `summary_author_coding.json` | The numbers of Table 1, written by `scripts/human_review_summary.py` |

## How the decisions were coded

Each card shows a ToS;DR point next to a finding. The three buttons were used as follows, for
all four decks.

| Decision | Meaning |
|---|---|
| accept | Same clause or practice, and the model's judgment agrees with the volunteers' |
| decline | Same clause or practice, but the judgment differs |
| unsure | Not the same clause or practice, so not a real match |

So a match counts as right when the decision is accept or decline. The short instructions printed
at the top of the HTML decks describe the buttons differently. The table above is the coding that
was actually used, and `scripts/human_review_summary.py` applies it.

Nine cards of set A were marked accept or decline with a note saying the topic differs. These are
not matches, and the script counts them as unsure.

In the missed decks, accept or decline marks a finding on a similar topic that comes from a
different clause. These are not counted as matches.
