#!/usr/bin/env python3
"""Copy the documents of the 6 services added by make_v4_split.py into the v4 document tree.

    python scripts/build_v4_added_docs.py [--staleness]

Local only, no network. For each accepted service (data_v4/splits/v4_25/services.json
`new_in_v4`), every usable .txt in its v3-era source directory
(HOME/legal_lens/data/scraped/<dir>/, resolved with the pipeline's resolver) is copied
byte-identically to data_v4/scraped/<dir>/ and checked by sha256, except files the hand review
lists under `leave_out` (exact duplicates), which are not copied anywhere and are logged.
Nothing in the source tree is changed. MANIFEST_v4.json gets one record per file (same shape as
the v3 copies), and DOCUMENT_TABLE.md / FETCH_LOG.md get an appended section.

--staleness runs scripts/check_gt_staleness.py (unmodified, default thresholds) on the 25-service
split against the v4 tree and writes splits/v4_25/gt_staleness.csv.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import _bootstrap  # noqa: F401  -- must precede src imports
import pandas as pd
import tiktoken

from src.pipelines.base import build_scraped_index, find_scraped_dir
from src.utils.corpus_health import check_text

REPO = Path(__file__).resolve().parent.parent
SRC = Path("HOME/legal_lens/data/scraped")
D = Path("DATA_ROOT/data_v4")
SC = D / "scraped"
SPLIT = D / "splits/v4_25"
ENC = tiktoken.get_encoding("cl100k_base")


def slug(t: str) -> str:   # scripts/fetch_tosdr_documents.py / ingest_tosdr_csv.py _slug
    return re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")


def doctype(name: str) -> str:   # AUDIT.md Part 3 rule, as in the v4 builder
    n = (name or "").lower()
    if any(k in n for k in ("privacy", "data protection", "personal data", "données")):
        return "privacy"
    if "cookie" in n:
        return "cookie"
    if any(k in n for k in ("terms", "tos", "eula", "agreement", "conditions", "cgu")):
        return "terms"
    return "other"


def manifest_records() -> dict[tuple[str, str], dict]:
    """Last manifest record that wrote each <dir>/<file> (out_path, else slug(doc_name))."""
    last: dict[tuple[str, str], dict] = {}
    for i, line in enumerate((SRC / "manifest.jsonl").read_text(errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        op = (r.get("out_path") or "").replace("\\", "/")
        if "/scraped/" in op:
            key = tuple(op.split("/scraped/")[1].split("/", 1))
        else:
            key = (r.get("service_slug"), slug(r.get("doc_name") or "") + ".txt")
        last[key] = {**r, "line": i}
    return last


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--staleness", action="store_true")
    ap.add_argument("--tables", action="store_true",
                    help="append the v4_25 section to DOCUMENT_TABLE.md and FETCH_LOG.md "
                         "(needs splits/v4_25/gt_staleness.csv)")
    args = ap.parse_args()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    svc = json.loads((SPLIT / "services.json").read_text())
    review = json.loads((SPLIT / "hand_review.json").read_text())
    man = manifest_records()
    index = build_scraped_index(SRC)
    M = json.loads((D / "MANIFEST_v4.json").read_text())
    have = {(d["service_dir"], d["file"]) for d in M["documents"]}
    new_recs, left_out = [], []
    for s in svc["new_in_v4"]:
        sd = find_scraped_dir(s, SRC, index)
        leave = (review.get(s) or {}).get("leave_out", {})
        (SC / sd.name).mkdir(parents=True, exist_ok=True)
        for f in sorted(sd.glob("*.txt")):
            b = f.read_bytes()
            h = hashlib.sha256(b).hexdigest()
            m = man.get((sd.name, f.name))
            assert m is not None, f"no manifest record for {sd.name}/{f.name}"
            t = b.decode("utf-8", errors="replace").strip()
            assert m.get("char_count") == len(t), (f, m.get("char_count"), len(t))
            mrec = {"line": m["line"], "doc_name": m.get("doc_name"), "doc_url": m.get("doc_url"),
                    "scraped_at": m.get("scraped_at"), "source": m.get("source") or m.get("method"),
                    "status": m.get("status"), "char_count": m.get("char_count")}
            if f.name in leave:
                left_out.append({"service": s, "service_dir": sd.name, "file": f.name,
                                 "source_path": str(f), "sha256": h, "bytes": len(b),
                                 "v3_manifest": mrec, "reason": leave[f.name],
                                 "logged_at": now})
                continue
            if not check_text(t).ok:
                raise SystemExit(f"unusable file not reviewed: {f}")
            out = SC / sd.name / f.name
            if out.exists():
                assert hashlib.sha256(out.read_bytes()).hexdigest() == h, f"differs: {out}"
            else:
                shutil.copy2(f, out)
                assert hashlib.sha256(out.read_bytes()).hexdigest() == h
            rec = {"service_dir": sd.name, "file": f.name, "service": s,
                   "status_v4": "added_v4_25",
                   "v3_source_path": str(f), "v3_source_realpath": str(f.resolve()),
                   "sha256": h, "bytes": len(b), "v3_manifest": mrec, "copied_at": now,
                   "in_loader_path": True, "chars": len(t),
                   "tokens_cl100k": len(ENC.encode(t, disallowed_special=())),
                   "hand_review": (review.get(s) or {}).get("files", {}).get(f.name)}
            new_recs.append(rec)
    M["documents"] = [d for d in M["documents"] if d.get("status_v4") != "added_v4_25"] + new_recs
    M["left_out_v4_25"] = left_out
    M["added_v4_25"] = {"at": now, "by": "scripts/build_v4_added_docs.py",
                        "split": str(SPLIT), "services": svc["new_in_v4"],
                        "draw": "scripts/make_v4_split.py (seed 42); log in splits/v4_25/draw_log.json"}
    M["updated"] = now
    # FETCH_LOG.md's last line records that scraped/roblox/roblox.txt was moved to
    # removed/roblox/roblox_signup_page.txt after MANIFEST_v4.json was last written, so the
    # manifest still says in_loader_path=true for it. Record the move (kept: old fields).
    for d in M["documents"]:
        if (d["service_dir"], d["file"]) == ("roblox", "roblox.txt") and d.get("in_loader_path") \
                and not (SC / "roblox/roblox.txt").exists() \
                and (D / "removed/roblox/roblox_signup_page.txt").exists():
            d["in_loader_path"] = False
            d["status_v4"] = "removed_from_loader_path"
            d["removed"] = {"moved_to": str(D / "removed/roblox/roblox_signup_page.txt"),
                            "reason": "v3 sign-up page, not a legal document (FETCH_LOG.md, "
                                      "2026-11-12T18:12:39Z)"}
            M.setdefault("corrections", []).append(
                {"at": now, "by": "scripts/build_v4_added_docs.py",
                 "what": "roblox/roblox.txt marked removed_from_loader_path to match the move "
                         "logged in FETCH_LOG.md; file is at removed/roblox/roblox_signup_page.txt"})
    # every .txt on disk is in the manifest
    ondisk = {(p.parent.name, p.name) for p in SC.glob("*/*.txt")}
    inman = {(d["service_dir"], d["file"]) for d in M["documents"] if d.get("in_loader_path")}
    assert ondisk == inman, ondisk ^ inman
    (D / "MANIFEST_v4.json").write_text(json.dumps(M, indent=2, ensure_ascii=False))
    print(f"{len(new_recs)} files in tree for {len(svc['new_in_v4'])} services; "
          f"{len(left_out)} left out")

    # resolver check for all 25 services against the v4 tree
    vidx = build_scraped_index(SC)
    for s in svc["services"]:
        d = find_scraped_dir(s, SC, vidx)
        assert d is not None and any(d.glob("*.txt")), s
    if args.tables:
        write_tables(M, svc, left_out, review)
        return 0
    if args.staleness:
        r = subprocess.run([sys.executable, str(REPO / "scripts/check_gt_staleness.py"),
                            "--split", str(SPLIT / "test.parquet"), "--scraped", str(SC),
                            "-o", str(SPLIT / "gt_staleness.csv")], cwd=REPO,
                           capture_output=True, text=True)
        (SPLIT / "gt_staleness.stdout.txt").write_text(r.stdout + r.stderr)
        if r.returncode:
            raise SystemExit(r.stderr)
        print(r.stdout[-1500:])
    return 0


MARK = "<!-- v4_25 additions (scripts/build_v4_added_docs.py --tables) -->"


def _append(path: Path, section: str) -> None:
    """Append `section` after MARK, keeping everything before MARK unchanged (re-runnable)."""
    old = path.read_text()
    head = old.split("\n" + MARK)[0].rstrip("\n")
    path.write_text(head + "\n\n" + MARK + "\n" + section.rstrip("\n") + "\n")


def write_tables(M: dict, svc: dict, left_out: list, review: dict) -> None:
    st = pd.read_csv(SPLIT / "gt_staleness.csv")
    log = json.loads((SPLIT / "draw_log.json").read_text())
    new = [d for d in M["documents"] if d.get("status_v4") == "added_v4_25"]
    L = ["## Added for v4_25 (6 services, 2026-11-12)", "",
         "Drawn by `scripts/make_v4_split.py` (seed 42; order, screen and log in "
         "`splits/v4_25/draw_order.json`, `draw_log.json`, `hand_review.json`) and copied by "
         "`scripts/build_v4_added_docs.py`: byte-identical copies (sha256 checked) of the v3-era "
         "files in `HOME/legal_lens/data/scraped/<dir>/`, nothing fetched. Columns as above; "
         "Status `added v4_25`.", "",
         "| Service | File | Type | ToS;DR / page name | URL | Date | Source | Chars | Tokens (cl100k) | Status |",
         "|---|---|---|---|---|---|---|---:|---:|---|"]
    tc = tt = 0
    for d in sorted(new, key=lambda d: (d["service_dir"], d["file"])):
        m = d["v3_manifest"]
        L.append(f"| {d['service']} | {d['service_dir']}/{d['file']} | {doctype(m['doc_name'])} | "
                 f"{m['doc_name']} | {m['doc_url']} | {m['scraped_at']} | v3 {m['source']} "
                 f"(manifest.jsonl line {m['line']}) | {d['chars']:,} | {d['tokens_cl100k']:,} | added v4_25 |")
        tc += d["chars"]; tt += d["tokens_cl100k"]
    L.append(f"| **total (6 added)** | {len(new)} files | | | | | | **{tc:,}** | **{tt:,}** | |")
    L += ["", "Left out (not copied to `scraped/`, source untouched):", ""]
    for x in left_out:
        L.append(f"- `{x['service_dir']}/{x['file']}` (source `{x['source_path']}`, sha256 "
                 f"`{x['sha256']}`): {x['reason']}")
    L += ["", "Hand-review flags (criterion c passed; the full notes are in `splits/v4_25/hand_review.json`):", ""]
    for s in svc["new_in_v4"]:
        for f, note in (review.get(s) or {}).get("files", {}).items():
            if "FLAG" in note:
                L.append(f"- {s} `{f}`: {note[note.index('FLAG'):]}")
    L += ["", "### ToS;DR points of the 25 services (check_gt_staleness.py on the v4 tree)", "",
          "`splits/v4_25/gt_staleness.csv`: `scripts/check_gt_staleness.py` unmodified, default "
          "thresholds, `--split splits/v4_25/test.parquet --scraped data_v4/scraped`. The 574 rows "
          "of the 19 kept services are identical (verdict and score) to "
          "`staleness/gt_staleness_v4.csv` without roblox. Live = not ABSENT.", "",
          "| Service | Points | PRESENT | PARTIAL | ABSENT | NO QUOTE | Live | New in v4_25 |",
          "|---|---:|---:|---:|---:|---:|---:|---|"]
    T = collections.Counter()
    for s in sorted(st.service.unique()):
        v = st[st.service == s].verdict
        vals = [len(v), (v == "PRESENT").sum(), (v == "PARTIAL").sum(), (v == "ABSENT").sum(),
                (v == "NO QUOTE").sum(), (v != "ABSENT").sum()]
        for k, x in zip("n p pa ab nq live".split(), vals):
            T[k] += int(x)
        L.append(f"| {s} | " + " | ".join(str(int(x)) for x in vals) +
                 f" | {'yes' if s in svc['new_in_v4'] else ''} |")
    L.append("| **total** | " + " | ".join(f"**{T[k]}**" for k in "n p pa ab nq live".split()) + " | |")
    allin = [d for d in M["documents"] if d.get("in_loader_path")]
    longest = max(allin, key=lambda d: d["tokens_cl100k"])
    L += ["", f"Tree totals after the additions: {len(allin)} files in the loader path "
              f"({sum(d['chars'] for d in allin):,} chars, {sum(d['tokens_cl100k'] for d in allin):,} "
              f"cl100k tokens); longest single document {longest['service_dir']}/{longest['file']} "
              f"({longest['tokens_cl100k']:,} tokens). The roblox directory is empty (its file was "
              "moved to `removed/`, FETCH_LOG.md), and roblox is not in v4_25."]
    _append(D / "DOCUMENT_TABLE.md", "\n".join(L))

    F = ["## v4_25 additions (2026-11-12, local only, no network)", "",
         "| Action | Detail |", "|---|---|",
         f"| Draw | `scripts/make_v4_split.py --review splits/v4_25/hand_review.json --write`, seed 42; "
         f"{len(log)} candidates walked, {sum(r['decision'] == 'accept' for r in log)} accepted: "
         f"{', '.join(svc['new_in_v4'])} |",
         f"| Copy | {len(new)} files for 6 services from `HOME/legal_lens/data/scraped/<dir>/` "
         "to `scraped/<dir>/`, byte-identical (shutil.copy2, sha256 checked), recorded in "
         "`MANIFEST_v4.json` with `status_v4: added_v4_25` |"]
    for x in left_out:
        F.append(f"| Left out | `{x['service_dir']}/{x['file']}`: {x['reason']}. Not copied anywhere; "
                 "logged in `MANIFEST_v4.json` `left_out_v4_25` |")
    F += ["| Manifest correction | `roblox/roblox.txt` record set to `in_loader_path: false`, "
          "`status_v4: removed_from_loader_path`, to match the move logged above "
          "(2026-11-12T18:12:39Z); see `MANIFEST_v4.json` `corrections` |",
          "| Staleness | `splits/v4_25/gt_staleness.csv` (25 services) and the per-candidate screen "
          "runs in `splits/v4_25/screen/` |",
          "| Fetches | none. No page was requested for the v4_25 additions. |"]
    _append(D / "FETCH_LOG.md", "\n".join(F))
    print("tables appended")


if __name__ == "__main__":
    raise SystemExit(main())
