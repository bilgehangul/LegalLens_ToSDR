#!/usr/bin/env python3
"""Shared CPU code for the v4 RQ3 redo (`rq3_v4_*` scripts).

Nothing here loads a language model or touches a GPU. The GPU scripts
(`rq3_v4_capture.py`, `rq3_v4_patch.py`) import only the text helpers from this file, and
the analysis script (`rq3_v4_probes.py`) imports the statistics.

What lives here, and why it is in one place:

* Text location. A quote is located in its document in normalised space (the same fold as
  `check_quote_provenance.norm`) and mapped back to raw character offsets, so activations are
  pooled over the right tokens even when punctuation or quotes differ. v3 did the same in
  `dump_finding_acts.py:59-102`; it is reimplemented here without the torch import.
* Sentence splitting. One deterministic splitter defines "a sentence" for S3 (selection) and
  S5 (contradictions), so both questions use the same unit.
* Cross-validation. One grouped-fold implementation with repeated random fold assignment,
  one way to compute AUC (mean over folds that contain both classes), and the number of
  folds actually used is always returned. v3 skipped one-class folds silently
  (`probe_spans.py:68-69`).
* Controls and statistics. Within-service label permutation (a distribution, not one draw),
  and a service-cluster bootstrap of AUC and of AUC differences that keeps the fitted
  models fixed and resamples services.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import unicodedata
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

REPO = Path(__file__).resolve().parent.parent

GRADES = ("good", "neutral", "bad", "blocker")
ADVERSE = frozenset({"bad", "blocker"})

# The fold of typographic characters used by scripts/check_quote_provenance.py (_FOLD).
# Copied, not imported, so this module has no dependency on that script's import path.
_FOLD = {
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "–": "-", "—": "-", "−": "-",
    " ": " ", "…": "...",
}


# ---------------------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------------------

def read_jsonl(path: Path | str) -> list[dict]:
    p = Path(path)
    out: list[dict] = []
    if not p.exists():
        return out
    for line in p.read_text(errors="replace").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def write_jsonl(path: Path | str, rows: Iterable[dict]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_json(path: Path | str, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default))


def _json_default(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_config(path: Path | str) -> dict:
    """Load configs/v4/rq3_v4.yaml as a plain dict (OmegaConf resolves ${...})."""
    from omegaconf import OmegaConf
    return OmegaConf.to_container(OmegaConf.load(str(path)), resolve=True)


def norm_service(s: object) -> str:
    """Identical to match_findings_to_gt.norm_service."""
    return " ".join(str(s or "").lower().split())


def grade(s: object) -> str:
    g = str(s or "").strip().lower()
    return g if g in GRADES else ""


def is_adverse(s: object) -> int:
    return int(grade(s) in ADVERSE)


# ---------------------------------------------------------------------------------------
# Text location
# ---------------------------------------------------------------------------------------

def norm_with_map(s: str) -> tuple[str, list[int]]:
    """Normalise like check_quote_provenance.norm and keep a map back to raw offsets.

    `out[i]` is the raw index of normalised character `i`. Same algorithm as
    dump_finding_acts.norm_with_map (v3), so v3 and v4 locate quotes the same way.
    """
    raw = str(s or "")
    out_chars: list[str] = []
    out_idx: list[int] = []
    prev_space = True
    for i, ch in enumerate(raw):
        c = unicodedata.normalize("NFKC", ch)
        c = _FOLD.get(c, c)
        c = c[:1] if c else " "
        c = c.lower()
        if not re.match(r"[a-z0-9]", c):
            if prev_space:
                continue
            out_chars.append(" ")
            out_idx.append(i)
            prev_space = True
        else:
            out_chars.append(c)
            out_idx.append(i)
            prev_space = False
    while out_chars and out_chars[-1] == " ":
        out_chars.pop()
        out_idx.pop()
    return "".join(out_chars), out_idx


class Locator:
    """Find quotes inside one document text, in normalised space, returning raw spans."""

    def __init__(self, text: str):
        self.text = text
        self.ntext, self.imap = norm_with_map(text)

    def find(self, quote: str) -> tuple[int, int] | None:
        nq = norm_with_map(quote)[0]
        if not nq:
            return None
        p = self.ntext.find(nq)
        if p < 0:
            return None
        lo = self.imap[p]
        hi = self.imap[p + len(nq) - 1] + 1
        return lo, hi

    def find_fragments(self, quote: str, min_words: int = 3, max_stretch: float = 3.0
                       ) -> list[tuple[int, int]] | None:
        """Locate a quote joined with ellipses, fragment by fragment, in document order.

        In v3, 406 of the 459 spine candidate quotes that could not be located verbatim
        were joined with an ellipsis (computed in this session over
        experiments/zero_shot/v2_v3-g327b-zs_0818_1106/candidates.jsonl). Each fragment
        of at least `min_words` words must be found after the previous one, and the whole
        stretch may not exceed `max_stretch` times the quote length. Returns the fragment
        spans, or None.
        """
        exact = self.find(quote)
        if exact:
            return [exact]
        parts = [p for p in re.split(r"\[\s*(?:\.\.\.|…)\s*\]|…|\.\.\.", quote)
                 if len(p.split()) >= min_words]
        if not parts:
            return None
        out: list[tuple[int, int]] = []
        npos = 0
        for p in parts:
            nq = norm_with_map(p)[0]
            if not nq:
                continue
            i = self.ntext.find(nq, npos)
            if i < 0:
                return None
            out.append((self.imap[i], self.imap[i + len(nq) - 1] + 1))
            npos = i + len(nq)
        if not out:
            return None
        if out[-1][1] - out[0][0] > max_stretch * max(1, len(quote)):
            return None
        return out

    def find_all(self, quote: str) -> list[tuple[int, int]]:
        nq = norm_with_map(quote)[0]
        out: list[tuple[int, int]] = []
        if not nq:
            return out
        start = 0
        while True:
            p = self.ntext.find(nq, start)
            if p < 0:
                return out
            out.append((self.imap[p], self.imap[p + len(nq) - 1] + 1))
            start = p + 1


# A sentence ends at . ! ? followed by whitespace and an upper-case letter, digit, quote,
# bracket or bullet, or at any line break. Legal documents put list items and headings on
# their own lines, so a line break is always a boundary. Abbreviations such as "e.g." and
# "i.e." are followed by a lower-case word in practice and therefore do not split.
_SENT_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9\"'(\[•\-*])")


def split_sentences(text: str, min_words: int = 1) -> list[tuple[int, int]]:
    """Deterministic sentence spans (raw character offsets) for a document."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for line in text.split("\n"):
        lstart = pos
        pos += len(line) + 1
        if not line.strip():
            continue
        cut = [0] + [m.end() for m in _SENT_END.finditer(line)] + [len(line)]
        for a, b in zip(cut[:-1], cut[1:]):
            seg = line[a:b]
            lead = len(seg) - len(seg.lstrip())
            trail = len(seg.rstrip())
            if trail <= lead:
                continue
            s, e = lstart + a + lead, lstart + a + trail
            if len(text[s:e].split()) >= min_words:
                spans.append((s, e))
    return spans


def overlap_chars(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def sentences_covered(span: tuple[int, int], sents: Sequence[tuple[int, int]],
                      min_share: float = 0.5) -> list[int]:
    """Indices of sentences that a quote span covers.

    A sentence counts when the quote covers at least `min_share` of the sentence, or the
    sentence covers at least `min_share` of the quote. The second clause keeps a short
    quote cut from a long sentence attached to that sentence.
    """
    out = []
    qlen = max(1, span[1] - span[0])
    for i, s in enumerate(sents):
        ov = overlap_chars(span, s)
        if not ov:
            continue
        if ov / max(1, s[1] - s[0]) >= min_share or ov / qlen >= min_share:
            out.append(i)
    return out


def char_span_to_tokens(offsets: Sequence[tuple[int, int]], lo: int, hi: int
                        ) -> tuple[int, int] | None:
    """Token index range [t0, t1) whose character offsets intersect [lo, hi).

    `offsets` is the tokenizer's offset mapping for the whole prompt string (fast
    tokenizers return it). Special tokens carry (0, 0) and never intersect a real span.
    """
    t0 = t1 = None
    for i, (a, b) in enumerate(offsets):
        if b <= a:
            continue
        if b > lo and a < hi:
            if t0 is None:
                t0 = i
            t1 = i + 1
    if t0 is None:
        return None
    return t0, t1


# ---------------------------------------------------------------------------------------
# Content-word overlap (the matcher's "same clause" rule)
# ---------------------------------------------------------------------------------------

def clause_overlap(a: object, b: object) -> float:
    """Delegates to scripts/match_findings_to_gt.clause_overlap so the rule cannot drift."""
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    from match_findings_to_gt import clause_overlap as _co  # noqa: E402
    return _co(a, b)


# ---------------------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------------------

def grouped_folds(groups: Sequence, k: int, seed: int) -> np.ndarray:
    """Assign whole groups to k folds, balancing rows, with a seeded random group order.

    GroupKFold in scikit-learn 1.5 is deterministic in group size, so repeating it gives
    the same folds every time. This shuffles the group order first and then places each
    group in the currently smallest fold, which keeps fold sizes close.
    """
    groups = np.asarray(groups)
    uniq = list(dict.fromkeys(groups.tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    size = collections.Counter(groups.tolist())
    uniq.sort(key=lambda g: -size[g])           # stable: largest first, ties keep shuffle
    load = [0] * k
    assign = {}
    for g in uniq:
        f = int(np.argmin(load))
        assign[g] = f
        load[f] += size[g]
    return np.array([assign[g] for g in groups.tolist()])


def auc(y: np.ndarray, s: np.ndarray) -> float:
    # Rank form of the AUC with average ranks for ties. It equals roc_auc_score and is
    # about 30 times faster on the small arrays the bootstrap calls it on.
    from scipy.stats import rankdata
    y = np.asarray(y)
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0 or len(np.unique(y)) < 2:
        return float("nan")
    r = rankdata(np.asarray(s, dtype=float))
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fold_mean_auc(y: np.ndarray, s: np.ndarray, fold: np.ndarray,
                  idx: np.ndarray | None = None) -> tuple[float, int]:
    """Mean of per-fold AUCs over folds holding both classes, and how many folds counted.

    `idx` optionally selects (with repetition, for the bootstrap) which rows enter.
    Per-fold, not pooled, because each fold has its own fitted model and scores from two
    models are not on one scale (the reason v3 settled on per-fold means,
    probe_findings_v3.py:219-233).
    """
    if idx is None:
        idx = np.arange(len(y))
    vals = []
    for f in np.unique(fold[idx]):
        m = idx[fold[idx] == f]
        if len(np.unique(y[m])) == 2:
            vals.append(auc(y[m], s[m]))
    return (float(np.mean(vals)) if vals else float("nan")), len(vals)


@dataclass
class ProbeSpec:
    """How a feature matrix is turned into a classifier inside one training fold."""
    pca: int | None = 64
    C_grid: Sequence[float] = (0.001, 0.01, 0.1, 1.0)
    inner_folds: int = 3
    standardize: bool = True
    max_iter: int = 2000


def _fit_lr(X, y, C, max_iter):
    from sklearn.linear_model import LogisticRegression
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LogisticRegression(C=C, max_iter=max_iter).fit(X, y)


def _choose_C(X, y, g, spec: ProbeSpec, seed: int) -> float:
    """Inner grouped CV over C. Falls back to the middle of the grid when it cannot run."""
    if len(spec.C_grid) == 1:
        return float(spec.C_grid[0])
    if len(np.unique(g)) < spec.inner_folds or min(np.bincount(y)) < spec.inner_folds:
        return float(spec.C_grid[len(spec.C_grid) // 2])
    inner = grouped_folds(g, spec.inner_folds, seed + 7919)
    best, bestC = -1.0, float(spec.C_grid[0])
    for C in spec.C_grid:
        s = np.full(len(y), np.nan)
        for f in range(spec.inner_folds):
            tr, te = inner != f, inner == f
            if len(np.unique(y[tr])) < 2:
                continue
            s[te] = _fit_lr(X[tr], y[tr], C, spec.max_iter).decision_function(X[te])
        ok = ~np.isnan(s)
        a, _ = fold_mean_auc(y[ok], s[ok], inner[ok])
        if np.isfinite(a) and a > best:
            best, bestC = a, float(C)
    return bestC


class FoldCache:
    """Per-fold standardised and PCA-reduced features, computed once.

    PCA never sees labels, so the reduced matrices can be reused across label
    permutations. That is what makes a 200-draw permutation null affordable.
    """

    def __init__(self, X: np.ndarray, fold: np.ndarray, spec: ProbeSpec, seed: int = 0):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        self.fold = fold
        self.parts: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[:, None]
        for f in np.unique(fold):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            Xtr, Xte = X[tr], X[te]
            if spec.standardize:
                sc = StandardScaler().fit(Xtr)
                Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
                Xtr = np.nan_to_num(Xtr)
                Xte = np.nan_to_num(Xte)
            k = spec.pca
            if k and Xtr.shape[1] > k:
                k = int(min(k, Xtr.shape[0] - 1))
                # Up to 2,000 training rows the exact SVD is used: it is faster than the
                # randomized solver when k is close to the rank, and it has no seed.
                solver = "full" if Xtr.shape[0] <= 2000 else "randomized"
                p = PCA(n_components=k, svd_solver=solver, random_state=seed).fit(Xtr)
                Xtr, Xte = p.transform(Xtr), p.transform(Xte)
            self.parts[int(f)] = (tr, te, Xtr.astype(np.float32), Xte.astype(np.float32))


def oof_scores_cached(cache: FoldCache, y: np.ndarray, groups: np.ndarray,
                      spec: ProbeSpec, seed: int = 0, fixed_C: dict | None = None
                      ) -> np.ndarray:
    """Out-of-fold decision scores from a FoldCache and labels y.

    With `fixed_C` ({fold: C}) the inner search is skipped. The permutation null uses the
    C each fold chose on the real labels, which keeps 200 draws affordable; the design
    document states this approximation.
    """
    s = np.full(len(y), np.nan)
    chosen = {}
    for f, (tr, te, Xtr, Xte) in cache.parts.items():
        if len(np.unique(y[tr])) < 2:
            continue
        C = (fixed_C or {}).get(f)
        if C is None:
            C = _choose_C(Xtr, y[tr], groups[tr], spec, seed + f)
        chosen[f] = C
        s[te] = _fit_lr(Xtr, y[tr], C, spec.max_iter).decision_function(Xte)
    if fixed_C is None:
        cache.chosen_C = chosen
    return s


def oof_scores_text(texts: Sequence[str], y: np.ndarray, groups: np.ndarray,
                    fold: np.ndarray, spec: ProbeSpec, ngram=(1, 2), min_df: int = 2,
                    seed: int = 0) -> np.ndarray:
    """Bag-of-words baseline: TF-IDF fitted inside each training fold, then L2 LR."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    texts = np.asarray(list(texts), dtype=object)
    s = np.full(len(y), np.nan)
    for f in np.unique(fold):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        if len(np.unique(y[tr])) < 2:
            continue
        vec = TfidfVectorizer(ngram_range=tuple(ngram), min_df=min_df,
                              sublinear_tf=True, lowercase=True)
        try:
            Xtr = vec.fit_transform(texts[tr])
        except ValueError:                       # empty vocabulary on a tiny fold
            vec = TfidfVectorizer(ngram_range=tuple(ngram), min_df=1, sublinear_tf=True)
            Xtr = vec.fit_transform(texts[tr])
        Xte = vec.transform(texts[te])
        C = _choose_C(Xtr, y[tr], groups[tr], spec, seed + int(f))
        s[te] = _fit_lr(Xtr, y[tr], C, spec.max_iter).decision_function(Xte)
    return s


def onehot(values: Sequence[str]) -> np.ndarray:
    cats = sorted({str(v) for v in values})
    idx = {c: i for i, c in enumerate(cats)}
    M = np.zeros((len(values), len(cats)), dtype=np.float32)
    for r, v in enumerate(values):
        M[r, idx[str(v)]] = 1.0
    return M


# ---------------------------------------------------------------------------------------
# Controls and statistics
# ---------------------------------------------------------------------------------------

def permute_within(y: np.ndarray, groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute labels inside each group. Each service keeps its own label rate."""
    out = y.copy()
    for g in np.unique(groups):
        m = np.where(groups == g)[0]
        out[m] = y[rng.permutation(m)]
    return out


def bootstrap_services(y: np.ndarray, groups: np.ndarray, fold: np.ndarray,
                       scores: dict[str, np.ndarray], n_boot: int, seed: int,
                       pairs: Sequence[tuple[str, str]] = ()) -> dict:
    """Service-cluster bootstrap of the fold-mean AUC of each score vector.

    Services are resampled with replacement and every row of a drawn service enters, as
    many times as it was drawn. The fitted models and their out-of-fold scores are fixed,
    so this measures evaluation uncertainty over services, not refitting variance. For
    each (a, b) in `pairs` it also returns the distribution of AUC(a) - AUC(b) on the same
    draws, which is the paired comparison every claim of "beats" rests on.
    """
    rng = np.random.default_rng(seed)
    svc = np.unique(groups)
    rows = {g: np.where(groups == g)[0] for g in svc}
    draws = {k: [] for k in scores}
    diffs = {f"{a}-{b}": [] for a, b in pairs}
    for _ in range(n_boot):
        pick = rng.choice(svc, size=len(svc), replace=True)
        idx = np.concatenate([rows[g] for g in pick])
        cur = {}
        for k, s in scores.items():
            ok = idx[~np.isnan(s[idx])]
            cur[k] = fold_mean_auc(y, s, fold, ok)[0]
            draws[k].append(cur[k])
        for a, b in pairs:
            diffs[f"{a}-{b}"].append(cur[a] - cur[b])

    def summ(v):
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        if not len(v):
            return {"lo": None, "hi": None, "n_valid": 0}
        return {"lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)),
                "n_valid": int(len(v))}

    out = {"n_boot": n_boot, "auc_ci": {k: summ(v) for k, v in draws.items()},
           "diff_ci": {}}
    for k, v in diffs.items():
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        out["diff_ci"][k] = {**summ(v),
                             "share_le_0": float(np.mean(v <= 0)) if len(v) else None}
    return out


@dataclass
class ProbeResult:
    auc: float
    n_folds_used: int
    scores: np.ndarray = field(repr=False)


def evaluate_matrix(X: np.ndarray, y: np.ndarray, groups: np.ndarray, spec: ProbeSpec,
                    n_folds: int, seeds: Sequence[int]) -> tuple[ProbeResult, list[FoldCache]]:
    """Repeated grouped CV on a dense matrix. Returns the mean over repeats.

    The returned `scores` are those of the first repeat, which the bootstrap uses.
    """
    caches, aucs, used, first = [], [], [], None
    for r, sd in enumerate(seeds):
        fold = grouped_folds(groups, n_folds, sd)
        c = FoldCache(X, fold, spec, seed=sd)
        s = oof_scores_cached(c, y, groups, spec, seed=sd)
        a, nf = fold_mean_auc(y, s, fold)
        aucs.append(a)
        used.append(nf)
        caches.append(c)
        if r == 0:
            first = s
    return ProbeResult(float(np.nanmean(aucs)), int(min(used)), first), caches


def permutation_null(caches: list[FoldCache], y: np.ndarray, groups: np.ndarray,
                     spec: ProbeSpec, n_perm: int, seed: int, within: bool = True
                     ) -> np.ndarray:
    """AUC under permuted labels, refitting the classifier on cached features.

    Uses the first repeat's folds. `within=True` permutes inside services (the primary
    null); `within=False` permutes globally (v3's control, kept for comparison).
    """
    rng = np.random.default_rng(seed)
    c = caches[0]
    out = np.empty(n_perm)
    for i in range(n_perm):
        yp = permute_within(y, groups, rng) if within else rng.permutation(y)
        s = oof_scores_cached(c, yp, groups, spec, seed=seed + i,
                              fixed_C=getattr(c, "chosen_C", None))
        out[i] = fold_mean_auc(yp, s, c.fold)[0]
    return out


def perm_p(observed: float, null: np.ndarray) -> float:
    null = null[np.isfinite(null)]
    return float((1 + np.sum(null >= observed)) / (1 + len(null)))


def class_counts(values: Iterable) -> dict:
    return dict(sorted(collections.Counter(values).items(), key=lambda kv: str(kv[0])))
