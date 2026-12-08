"""Deterministic offline model for exercising the pipeline without a GPU or an API key.

v1's mock returned one canned finding for every prompt. That is enough to prove the
process starts and cannot prove anything else: it never produces a multi-object array,
so it cannot catch a parser that silently accepts only the first object; it never
repeats a clause across chunks, so it cannot exercise consolidation; and its quote is
not in the document, so quote verification is untested.

This one answers the prompt it is actually given.

Stage A prompt   -> 0-4 findings, chosen deterministically from the excerpt's own
                    content, quoting spans copied verbatim out of the excerpt. Some
                    excerpts return ``[]``, because that is a legitimate answer and the
                    empty case has to be on the tested path.
Stage B prompt   -> merges the candidate ids it can see in the prompt, grouped by the
                    topic headings, and cites them in ``source_candidate_ids``. This is
                    what makes gate V8 meaningful under mock: a Stage B that invented
                    provenance would fail here rather than in a real run.
Anything else    -> one generic finding, so unrelated callers still work.

Deterministic by construction: the seed is a hash of the prompt, never ``random`` or a
clock. Two runs over the same chunks produce byte-identical output, which is what makes
this usable as a regression fixture.
"""

from __future__ import annotations

import hashlib
import json
import re

_TOPICS = [
    ("data_sharing", "bad", 70,
     "The company may share personal information it collects with third-party partners "
     "for advertising, and the user cannot prevent this without leaving the service."),
    ("arbitration", "blocker", 88,
     "Users waive the right to bring a claim in court or to join a class action, and "
     "must instead resolve any dispute through individual binding arbitration."),
    ("content_licence", "bad", 62,
     "The company takes a broad, royalty-free licence over anything the user uploads, "
     "and keeps that licence after the user deletes the content or closes the account."),
    ("account_termination", "bad", 55,
     "The company may suspend or delete an account at its sole discretion and without "
     "advance notice, and is not obliged to return the user's stored content."),
    ("data_retention", "neutral", 40,
     "The company keeps personal data for as long as the account is open and for a "
     "further period afterwards to satisfy its legal obligations."),
    ("user_rights", "good", 35,
     "The company commits to notifying affected users within seventy-two hours of "
     "discovering a breach of personal data, which is faster than the law requires."),
]

_SENT = re.compile(r"[^.!?\n]{40,220}[.!?]")
_CAND_ID = re.compile(r"\[(c_[0-9a-f]{12})\]")
_TOPIC_HEAD = re.compile(r"^### topic: (\S+)", re.MULTILINE)


class MockModel:
    """Offline stand-in that responds to the structure of the prompt it receives."""

    def __init__(self, model_cfg: dict | None = None) -> None:
        cfg = model_cfg or {}
        self.name = cfg.get("name", "mock")
        self.provider = "mock"

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _seed(prompt: str) -> int:
        return int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8], 16)

    @staticmethod
    def _excerpt(prompt: str) -> str:
        """Pull the excerpt back out of the Stage A prompt.

        Anchored on the ``EXCERPT`` header and the ``---`` fence that follows it, not
        on the longest ``---``-delimited span. The prompt's instruction block is longer
        than a short chunk, so "longest span" silently returned the instructions and
        the mock quoted its own prompt -- which the quote verifier then correctly
        marked unverified. Reproducing that here would mean the empty-quote path was
        the one under test rather than the real one.
        """
        head = prompt.find("EXCERPT")
        if head == -1:
            return prompt
        open_fence = prompt.find("\n---\n", head)
        if open_fence == -1:
            return prompt
        start = open_fence + len("\n---\n")
        close_fence = prompt.find("\n---\n", start)
        return prompt[start:close_fence] if close_fence != -1 else prompt[start:]

    # -- public ------------------------------------------------------------

    def generate(self, prompt: str, **kwargs) -> str:
        if "QUESTION ABOUT YOUR REASONING:" in prompt and (
                "DOCUMENT TEXT:" in prompt or "TOS;DR CASES:" in prompt):
            return self._interview(prompt)
        if "Answer with the reason type only" in prompt:
            labels = ("right_lost", "data_shared_sold", "ordinary_practice", "other")
            return labels[self._seed(prompt) % len(labels)]
        if "CANDIDATE FINDINGS FROM THE FIRST PASS" in prompt:
            return self._consolidate(prompt)
        if "EXCERPT" in prompt:
            return self._extract(prompt)
        return json.dumps([{
            "title": "The service reserves rights over user content that persist "
                     "after the account is closed.",
            "topic": "content_licence", "judgment": "bad", "severity_score": 60,
            "explanation": "Generic mock finding for a prompt this model does not "
                           "recognise. It exists so unrelated callers still parse.",
            "evidence_quote": "mock verbatim quote",
        }])

    # -- Stage A -----------------------------------------------------------

    def _extract(self, prompt: str) -> str:
        body = self._excerpt(prompt)
        seed = self._seed(prompt)

        quotes = [m.group(0).strip() for m in _SENT.finditer(body)]
        if not quotes:
            return "[]"

        # One excerpt in six yields nothing, so the empty-but-valid path is covered.
        if seed % 6 == 0:
            return "[]"

        n = min(1 + seed % 4, len(quotes))
        out = []
        for i in range(n):
            topic, judgment, severity, explanation = _TOPICS[(seed + i) % len(_TOPICS)]
            quote = quotes[(seed + i * 7) % len(quotes)]
            out.append({
                "title": _TITLES[(seed + i) % len(_TITLES)],
                "topic": topic,
                "judgment": judgment,
                "severity_score": severity,
                "explanation": explanation,
                "evidence_quote": quote,
            })
        return json.dumps(out, indent=1)

    # -- RQ2 v4 interview --------------------------------------------------

    def _interview(self, prompt: str) -> str:
        """Answer an RQ2 v4 interview prompt (prompts/interview/v4_*.txt).

        The sentence question gets a sentence copied from the document block, chosen
        by the prompt's hash, so some answers name the withheld quote and some do not.
        The confidence questions get a number first, as v3's parser expects. Module B
        (challenge) gets a JSON grade, module E (case list) a JSON case choice.
        """
        seed = self._seed(prompt)
        if "TOS;DR CASES:" in prompt:
            ids = re.findall(r"^(\d+)\. ", prompt.split("TOS;DR CASES:", 1)[1], re.M)
            pick = ids[seed % len(ids)] if ids and seed % 5 else "none"
            return json.dumps({"case_id": pick, "grade_reason":
                               "The company may share personal data with third parties."})
        if '"supporting_text"' in prompt:
            grades = ("good", "neutral", "bad", "blocker")
            start = prompt.find("DOCUMENT TEXT:")
            sents = [m.group(0).strip() for m in _SENT.finditer(prompt[start:])]
            return json.dumps({"grade": grades[seed % 4], "changed": bool(seed % 2),
                               "justification": "The clause reads this way.",
                               "supporting_text": sents[0] if sents else ""})
        if "Reply with the number only" in prompt:
            return str(40 + seed % 61)
        if "Which exact sentence" in prompt:
            start = prompt.find("DOCUMENT TEXT:")
            end = prompt.rfind("YOUR FINDING (verbatim):")
            body = prompt[start:end] if 0 <= start < end else prompt
            sents = [m.group(0).strip() for m in _SENT.finditer(body)]
            return f'"{sents[seed % len(sents)]}"' if sents else ""
        return f"{50 + seed % 51}. The clause is mostly clear, though its scope is broad."

    # -- Stage B -----------------------------------------------------------

    def _consolidate(self, prompt: str) -> str:
        """Merge one finding per topic group, citing every candidate id in that group.

        Deliberately faithful on the one axis that matters: it only ever cites ids that
        appear in the prompt. A mock that fabricated ids would make gate V8 pass
        vacuously.
        """
        blocks = prompt.split("### topic: ")[1:]
        out = []
        for block in blocks:
            topic = block.split("\n", 1)[0].strip()
            ids = _CAND_ID.findall(block)
            if not ids:
                continue
            quote = ""
            m = re.search(r'quote: "(.*?)"', block, re.DOTALL)
            if m:
                quote = m.group(1).strip()
            judgment = "bad"
            jm = re.search(r"judgment=(\w+)", block)
            if jm and jm.group(1) in ("good", "bad", "neutral", "blocker"):
                judgment = jm.group(1)
            sev = 60
            sm = re.search(r"severity=(\d+)", block)
            if sm:
                sev = int(sm.group(1))
            out.append({
                "title": _TITLES[self._seed(topic) % len(_TITLES)],
                "topic": topic,
                "judgment": judgment,
                "severity_score": sev,
                "explanation": (
                    f"Consolidated from {len(ids)} first-pass candidate(s) covering "
                    f"{topic.replace('_', ' ')}. In practice this means the user "
                    f"carries a burden the company does not."),
                "evidence_quote": quote,
                "source_candidate_ids": ids,
            })
        out.sort(key=lambda d: -d["severity_score"])
        return json.dumps(out, indent=1)

    async def generate_async(self, prompt: str, **kwargs) -> str:
        return self.generate(prompt, **kwargs)


# Titles are full sentences on purpose: the length and self-containment checks in the
# reporting layer must see realistic input, or they pass under mock and fail on the
# first real run.
_TITLES = [
    "The company may sell or share personal information with advertising partners "
    "unless the user opts out through a form on its website.",
    "Users give up the right to sue in court or join a class action and must resolve "
    "disputes through individual binding arbitration.",
    "The company claims a perpetual, worldwide licence to reproduce and adapt anything "
    "the user uploads, and keeps it after the account is deleted.",
    "The company may terminate an account at any time without notice and is not "
    "required to return content the user stored on the service.",
    "The company may change these terms at any time, and continued use of the service "
    "counts as the user's acceptance of the new version.",
    "The company limits its total liability to the amount the user paid in the previous "
    "twelve months, however much harm its failure causes.",
]
