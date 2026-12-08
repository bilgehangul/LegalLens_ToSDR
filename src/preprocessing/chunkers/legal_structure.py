"""Structure-aware chunker for the scraped legal corpus.

This is the chunker every v2 arm uses. It exists because v1's chunkers were wrong on
this specific corpus in ways that were silent:

- ``ParagraphChunker`` splits on ``"\\n\\n"``. Not one of the 1,281 scraped files
  contains that sequence. The scraper emitted blank lines as a line holding a single
  space, so the separator on disk is ``"\\n \\n"``. The chunker therefore returned
  exactly one chunk -- the whole document -- every time, for every document. Arms
  configured for ``paragraph`` were reading whole documents while arms configured for
  ``fixed_token`` were reading fragments, and nothing in the outputs recorded which.
- ``StructureAwareChunker`` looks for markdown ``#`` or HTML ``<hN>``. This corpus is
  plain text and has neither, so it falls through and is also a no-op here.
- ``RecursiveChunker`` has no accumulator and emits one chunk per line.

Measured on the corpus (see ``scripts/verify_chunking.py``):

- 579/1281 files have blank-line structure once whitespace-only lines are recognised.
- The other 702 have none, but a median of 80 non-blank lines; only 2 files are a
  single line. 35% of them use numbered clauses, 32% have ALL-CAPS headings.

So no single separator works, and the design is a cascade: find every plausible
boundary, rank them by strength, then accumulate text up to a token budget and cut at
the strongest boundary available near that budget.

Two design choices worth stating:

*Offsets are computed on the original text, never on a normalised copy.* Normalising
``"\\n \\n"`` to ``"\\n\\n"`` would shift every subsequent offset and break the
round-trip guarantee. Whitespace-only lines are detected in place instead.

*Token counting uses one fixed tokenizer (tiktoken cl100k_base) for every arm*, not
each model's own tokenizer. It is a proxy for Gemma's tokenizer and slightly
mis-estimates, but it is the same proxy everywhere, so all arms receive byte-identical
chunks and remain comparable. Chunks differing per model is the defect being fixed;
a few percent of sizing error is the price.
"""

from __future__ import annotations

import re

from src.preprocessing.chunkers.base import BaseChunker, count_tokens
from src.utils.schema import Chunk, Document

# Boundary strengths, strongest first. The accumulator prefers to cut at the highest
# strength available inside its search window.
BREAK_SECTION = 4   # blank line (possibly whitespace-only)
BREAK_HEADING = 3   # a line that looks like a heading or a numbered clause opener
BREAK_LINE = 2      # a plain line break
BREAK_SENTENCE = 1  # a sentence end inside a line
BREAK_NONE = 0      # a hard split inside a run of text with no boundary at all

# A numbered or lettered clause opener: "3.", "3.1.4", "(a)", "(iv)", "ARTICLE V",
# "Section 12". These start a new obligation and are good places to cut.
_CLAUSE_RE = re.compile(
    r"^\s{0,8}(?:"
    r"\d{1,2}(?:\.\d{1,3}){0,3}[.)]\s"        # 3.  3.1)  3.1.4.
    r"|\(\s?[a-zA-Z]\s?\)\s"                   # (a)  ( B )
    r"|\(\s?(?:i|ii|iii|iv|v|vi|vii|viii|ix|x)+\s?\)\s"   # (iv)
    r"|(?:ARTICLE|Article|SECTION|Section|Clause|CLAUSE)\s+[0-9IVXLC]+"
    r")"
)

# Sentence end: terminal punctuation, optional closing quote/bracket, then whitespace.
# The whitespace run is group 1 and its start is the cut point. Written this way rather
# than as a lookbehind because the closer is optional, and Python's `re` rejects a
# variable-width lookbehind.
# Guarded against the common legal abbreviations that would otherwise split mid-clause.
_SENTENCE_RE = re.compile(r"[.!?][\"')\]]?(\s+)")
_ABBREV = re.compile(
    r"(?:^|\s)(?:No|Nos|Inc|Ltd|LLC|Corp|Co|St|Ave|Mr|Mrs|Ms|Dr|Jr|Sr|vs|v|etc|"
    r"e\.g|i\.e|cf|al|approx|Sec|Art|par|para|pp|Fig|U\.S|U\.K|E\.U)\.$"
)


def _is_blank(line: str) -> bool:
    """True for an empty line or one holding only whitespace.

    The whitespace case is the entire reason this module exists: every 'blank' line in
    this corpus is a single space, so ``line == ""`` misses all of them.
    """
    return not line.strip()


def _is_heading(line: str) -> bool:
    """Heuristic heading test, tuned to this corpus.

    Accepts a numbered/lettered clause opener, or a short line that is ALL CAPS or
    Title Case and does not end like a sentence. Deliberately conservative: a false
    negative costs a slightly worse cut point, a false positive fragments the text.
    """
    s = line.strip()
    if not s or len(s) > 120:
        return False
    if _CLAUSE_RE.match(line):
        return True
    if s.endswith((".", ";", ",", ":")) and not s.isupper():
        return False
    words = s.split()
    if not (1 <= len(words) <= 12):
        return False
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return False
    if all(c.isupper() for c in letters):
        return True
    # Title Case: most words capitalised, and it does not read as a sentence.
    caps = sum(1 for w in words if w[:1].isupper())
    return caps >= max(2, int(0.8 * len(words))) and not s.endswith(".")


def _atomize(text: str) -> list[tuple[int, int, int, bool]]:
    """Split *text* into contiguous atoms covering ``[0, len(text))``.

    Returns ``(start, end, break_strength_before, is_heading)`` tuples. Trailing
    whitespace and the newline belong to the atom that precedes them, so the atoms
    tile the document exactly -- that is what makes the coverage invariant provable.
    """
    atoms: list[tuple[int, int, int, bool]] = []
    pos = 0
    pending = BREAK_SECTION  # start of document counts as a section break
    n = len(text)

    while pos < n:
        nl = text.find("\n", pos)
        line_end = n if nl == -1 else nl + 1          # include the newline
        line = text[pos:line_end]

        if _is_blank(line):
            # Attach the blank run to the previous atom and raise the pending break.
            if atoms:
                s, e, b, h = atoms[-1]
                atoms[-1] = (s, line_end, b, h)
            else:
                atoms.append((pos, line_end, BREAK_SECTION, False))
            pending = BREAK_SECTION
            pos = line_end
            continue

        heading = _is_heading(line)
        strength = BREAK_HEADING if heading else pending
        if pending == BREAK_SECTION:
            strength = BREAK_SECTION

        if heading:
            atoms.append((pos, line_end, max(strength, BREAK_HEADING), True))
        else:
            # Split the line into sentences so long unbroken lines still have cut
            # points. 55% of this corpus has no blank lines at all.
            atoms.extend(_split_sentences(text, pos, line_end, strength))

        pending = BREAK_LINE
        pos = line_end

    return atoms


def _split_sentences(
    text: str, start: int, end: int, first_strength: int
) -> list[tuple[int, int, int, bool]]:
    """Split one line into sentence atoms, contiguous over ``[start, end)``."""
    body = text[start:end]
    cuts = [m.start(1) for m in _SENTENCE_RE.finditer(body)
            if not _ABBREV.search(body[:m.start(1)])]
    if not cuts:
        return [(start, end, first_strength, False)]

    out: list[tuple[int, int, int, bool]] = []
    prev = 0
    for c in cuts:
        out.append((start + prev, start + c, first_strength if not out else BREAK_SENTENCE, False))
        prev = c
    out.append((start + prev, end, BREAK_SENTENCE, False))
    # Drop any zero-length atoms produced by adjacent cuts.
    return [a for a in out if a[1] > a[0]]


class LegalStructureChunker(BaseChunker):
    """Greedy token-budget accumulator that cuts at the strongest nearby boundary.

    Parameters
    ----------
    max_tokens:
        Target ceiling for a chunk. Soft: a single atom longer than this is emitted
        whole rather than cut mid-sentence, and is reported by the verifier.
    overlap:
        Approximate tokens of trailing context repeated at the head of the next chunk.
        Overlap affects ``text``/``start_char``/``end_char`` but never the core span,
        so document coverage stays exactly 1x.
    min_tokens:
        Chunks below this are merged forward, so a stray heading does not become a
        chunk on its own.
    """

    strategy_name = "legal_structure"

    def __init__(
        self,
        max_tokens: int = 1024,
        overlap: int = 128,
        min_tokens: int = 64,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if not 0 <= overlap < max_tokens:
            raise ValueError("overlap must be >= 0 and < max_tokens")
        self.max_tokens = max_tokens
        self.overlap = overlap
        self.min_tokens = min_tokens

    # -- internals ---------------------------------------------------------

    def _group(self, atoms: list[tuple[int, int, int, bool]], text: str) -> list[tuple[int, int]]:
        """Group atoms into core spans, cutting at the strongest boundary near budget."""
        groups: list[tuple[int, int]] = []
        cur: list[int] = []          # indices of atoms in the current group
        cur_tok = 0

        for i, (s, e, _strength, _h) in enumerate(atoms):
            tok = count_tokens(text[s:e])

            if cur and cur_tok + tok > self.max_tokens:
                cut = self._best_cut(atoms, cur, text)
                groups.append((atoms[cur[0]][0], atoms[cut][1]))
                # Atoms after the chosen cut return to the next group.
                carry = cur[cur.index(cut) + 1:]
                cur = carry
                cur_tok = sum(count_tokens(text[atoms[j][0]:atoms[j][1]]) for j in cur)

            cur.append(i)
            cur_tok += tok

        if cur:
            groups.append((atoms[cur[0]][0], atoms[cur[-1]][1]))

        return self._merge_small(groups, text)

    def _best_cut(
        self, atoms: list[tuple[int, int, int, bool]], cur: list[int], text: str
    ) -> int:
        """Pick the atom index to end the current chunk on.

        Searches the last third of the accumulated atoms for the strongest boundary.
        Restricting to the tail keeps chunks near the budget instead of collapsing to
        the first section break; without it, a document whose sections are all short
        would produce one chunk per section and lose the budget entirely.
        """
        if len(cur) == 1:
            return cur[0]
        window_start = max(1, int(len(cur) * 2 / 3))
        best_idx, best_strength = cur[-1], -1
        # A boundary sits *before* an atom, so cutting "at" atom j means ending on j-1.
        for pos in range(window_start, len(cur)):
            j = cur[pos]
            strength = atoms[j][2]
            if strength > best_strength:
                best_strength, best_idx = strength, cur[pos - 1]
        return best_idx if best_strength > BREAK_NONE else cur[-1]

    def _merge_small(self, groups: list[tuple[int, int]], text: str) -> list[tuple[int, int]]:
        """Merge undersized groups forward so headings do not stand alone."""
        if len(groups) <= 1:
            return groups
        out: list[tuple[int, int]] = []
        for s, e in groups:
            if out and count_tokens(text[s:e]) < self.min_tokens:
                ps, _pe = out[-1]
                out[-1] = (ps, e)
            else:
                out.append((s, e))
        # A too-small first group merges into the second instead.
        if len(out) > 1 and count_tokens(text[out[0][0]:out[0][1]]) < self.min_tokens:
            out[1] = (out[0][0], out[1][1])
            out.pop(0)
        return out

    def _headings_before(
        self, atoms: list[tuple[int, int, int, bool]], text: str, offset: int
    ) -> list[str]:
        """Most recent headings at or before *offset*, outermost first."""
        found = [text[s:e].strip() for s, e, _b, h in atoms if h and s <= offset]
        return found[-2:]

    # -- public API --------------------------------------------------------

    def chunk(self, doc: Document, **kwargs) -> list[Chunk]:
        text = doc.raw_text
        if not text:
            return []

        atoms = _atomize(text)
        cores = self._group(atoms, text)

        chunks: list[Chunk] = []
        for idx, (cs, ce) in enumerate(cores):
            # Extend the start backwards by roughly `overlap` tokens for context.
            ss = cs
            if self.overlap and idx > 0:
                ss = self._back_off(text, cs, self.overlap)

            body = text[ss:ce]
            heads = self._headings_before(atoms, text, cs)
            c = self._make_chunk(
                doc_id=doc.doc_id,
                text=body,
                index=idx,
                section_heading=heads[-1] if heads else None,
                service_name=doc.service_name,
                document_type=doc.document_type,
            )
            c.start_char, c.end_char = ss, ce
            c.core_start_char, c.core_end_char = cs, ce
            c.heading_path = heads
            chunks.append(c)

        return chunks

    @staticmethod
    def _back_off(text: str, pos: int, tokens: int) -> int:
        """Walk back from *pos* to roughly *tokens* tokens of preceding context."""
        lo = max(0, pos - tokens * 6)   # ~6 chars/token upper bound, then trim
        window = text[lo:pos]
        while count_tokens(window) > tokens and len(window) > 1:
            window = window[len(window) // 8 or 1:]
        start = pos - len(window)
        # Prefer to begin at a word boundary rather than mid-token.
        m = re.search(r"\s", text[start:pos])
        return start + m.start() + 1 if m else start
