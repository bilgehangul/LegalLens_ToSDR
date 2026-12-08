#!/usr/bin/env python3
"""What date is each v4 document version from?  Writes data_v4/DOCUMENT_DATES.md + document_dates.json.

    python scripts/build_v4_document_dates.py

Local only. For every document in the v4 loader path (data_v4/MANIFEST_v4.json, in_loader_path)
of the 25 services in data_v4/splits/v4_25/services.json it records:

  - source kind: v3 `aiohttp` (live fetch, scripts/fetch_tosdr_documents.py), v3 `csv` (text
    copied from the ToS;DR documents CSV by scripts/ingest_tosdr_csv.py; the CSV is not on disk),
    or v4 scrape.py fetch (data_v4/FETCH_LOG.md);
  - fetch / ingest date: manifest `scraped_at` (fetch time for aiohttp, ingest time for csv) or
    the v4 `fetched_at_utc`;
  - ToS;DR-side date: `documents[].created_at` / `updated_at` of the matching ToS;DR document
    record in data/raw/tosdr_services/<id>.json (matched by exact URL, then by name);
  - in-text date: a line of the stored text, chosen by hand from a regex scan (IN_TEXT below);
    the script asserts the quoted excerpt is on that line, verbatim;
  - per service, the range of `points[].created_at` / `updated_at` over the points in the split.
"""
from __future__ import annotations

import collections
import json
from datetime import datetime, timezone
from pathlib import Path

import _bootstrap  # noqa: F401  -- must precede src imports
import pandas as pd

from src.pipelines.base import build_scraped_index, find_scraped_dir

D =Path("DATA_ROOT/data_v4")
RAW = Path("HOME/legal_lens/data/raw/tosdr_services")
SPLIT = D / "splits/v4_25"

# (service_dir/file) -> list of (line, verbatim excerpt, what it is). Chosen by reading the
# regex-scan hits; excerpts are asserted to occur on the given line.
IN_TEXT: dict[str, list[tuple[int, str, str]]] = {
    "10minutemail/privacy_policy.txt": [(53, "Last updated: March 23, 2020", "last updated")],
    "apple/apple_support_communities_use_agreement.txt": [(1, "Updated April 30, 2020", "updated")],
    "apple/apple_website_terms_of_use.txt": [(54, "Updated by The Apple Legal Team on Nov. 20, 2009", "updated")],
    "apple/game_center_terms_and_conditions.txt": [(188, "Last updated: September 15, 2013", "last updated")],
    "apple/icloud_terms_of_service.txt": [(167, "Last revised: September 15, 2025", "last revised")],
    "apple/itunes_terms_of_service.txt": [(188, "Last Updated: September 15, 2025", "last updated")],
    "apple/privacy_policy.txt": [(4, "Updated July 30, 2025", "updated")],
    "apple/shazam_terms_of_use.txt": [(14, "General Effective September, 2019", "effective")],
    "askfm/cookie_policy.txt": [(2, "Effective Date: 2020-09-21", "effective")],
    "askfm/privacy_policy.txt": [(2, "Effective Date: 2020-09-21", "effective")],
    "askfm/terms_of_use.txt": [(2, "Effective Date: 2020-09-21", "effective")],
    "atlassian_incl_trello_bitbucket/atlassian_cloud_tos.txt": [(74, "Effective starting: August 6, 2019", "effective")],
    "atlassian_incl_trello_bitbucket/cookies_tracking_notice.txt": [(75, "Effective Starting:\xa0May 25, 2018", "effective")],
    "atlassian_incl_trello_bitbucket/merged_into_document_152_by_user_6.txt": [(2, "Effective starting: November 1, 2018", "effective")],
    "atlassian_incl_trello_bitbucket/operations_and_security.txt": [(222, "January 2020 – Updates to the following sections", "latest entry of the page's change log")],
    "atlassian_incl_trello_bitbucket/privacy_policy.txt": [(76, "Effective starting: October\xa031, 2020", "effective")],
    "atlassian_incl_trello_bitbucket/trello_privacy_policy.txt": [(101, "Effective starting: October\xa031, 2020", "effective")],
    "atlassian_incl_trello_bitbucket/customer_agreement.txt": [(6, "Effective starting: October 1, 2026", "effective")],
    "cisco/website_terms_of_use.txt": [(66, "These terms were last updated on 09/07/2018 and are effective immediately.", "last updated")],
    "crains_chicago_business/privacy_policy.txt": [(8, "Effective starting: January 1, 2020", "effective")],
    "crowdmark/privacy_policy.txt": [(81, "Privacy Policy last updated: June 13, 2025", "last updated")],
    "crowdmark/terms_of_service.txt": [(70, "Terms of Service last updated: February 17, 2022.", "last updated")],
    "doctolib/cookie_policy.txt": [(73, "Date: 21/06/2021", "date line at the end of the policy")],
    "doctolib/privacy_policy_update_october_2020.txt": [(6, "Version octobre 2020", "version")],
    "doctolib/terms_and_conditions.txt": [(6, "Version octobre 2020", "version")],
    "fur_affinity/acceptable_upload_policy.txt": [(2, "Updated - 1/9/2025", "updated (day/month order not stated)")],
    "fur_affinity/code_of_conduct.txt": [(2, "Updated - 3/9/2022", "updated (day/month order not stated)")],
    "fur_affinity/privacy_policy.txt": [(2, "Updated - 11/5/2021", "updated (day/month order not stated)")],
    "fur_affinity/terms_of_service.txt": [(2, "Updated - 4/11/2019", "updated (day/month order not stated)")],
    "google_analytics/google_analytics_terms_of_service.txt": [(79, "Last Updated May 15, 2023", "last updated")],
    "google_analytics/policy_requirements_for_google_analytics_advertising_features.txt": [(22, "This policy was last updated May 16, 2024.", "last updated")],
    "google_analytics/google_privacy_policy.txt": [(49, "Effective October 16, 2026", "effective")],
    "instabridge/privacy_policy.txt": [(3, "EFFECTIVE DATE: 2026-04-10", "effective")],
    "leetify/privacy_policy.txt": [(9, "Last modified: June 3, 2019", "last modified")],
    "leetify/terms_of_service.txt": [(34, "Effective date: 3 June 2019", "effective")],
    "pexgle/content_policy.txt": [(75, "Last updated: January 21, 2019.", "last updated")],
    "pexgle/terms_and_conditions.txt": [(66, "Last updated: January 21, 2019", "last updated")],
    "privacy-guides/privacy_policy.txt": [(79, "This version of our privacy statement took effect October 9th, 2019.", "effective")],
    "tumblr/privacy_policy.txt": [(1, "Last Modified: 2020-11-10", "last modified")],
    "tumblr/terms_of_service.txt": [(1, "Last Modified: 2019-09-25", "last modified")],
    "vpnac/privacy_policy.txt": [(14, "Latest policy update: 25/05/2018", "last updated")],
    "bandcamp/privacy_policy.txt": [(11, "Privacy Policy Effective Date: May 25, 2018", "effective")],
    "bandcamp/terms_of_use.txt": [(11, "Bandcamp Terms of Use Effective Date: November 17, 2017", "effective"),
                                  (269, "November 17, 2017: Added Fees and Payments", "latest entry of the change log")],
    "forbes/privacy_statement.txt": [(2, "Last updated: April 23, 2026", "last updated")],
    "forbes/terms_and_conditions.txt": [(2, "Revised and posted as of the Effective Date: March 31, 2024", "effective")],
    "moodle/cookies_policy.txt": [(2, "Effective: 6 June 2018", "effective"),
                                  (1, "ChrisApril 4, 2019October 4, 2021", "page byline chrome (author, published, modified dates of the web page; not stated as the policy date)")],
    "moodle/privacy_notice.txt": [(207, "Last updated: November 2020", "last updated"),
                                  (1, "ChrisApril 4, 2019October 4, 2021", "page byline chrome (author, published, modified dates of the web page; not stated as the policy date)")],
    "orchid_vpn/privacy_policy.txt": [(19, "This Privacy Policy was last updated on: Friday, August 16th, 2019.", "last updated (the text appears 3 times in the file; also lines 39, 64)")],
    "sparknotes/terms_of_use.txt": [(327, "These terms were last revised on August 6, 2010.", "last revised")],
}
# v4 fetches: the ToS;DR document they stand in for (FETCH_LOG.md / DOCUMENT_TABLE.md)
V4_TOSDR_DOC = {
    "google_analytics/google_privacy_policy.txt": ("url", "https://www.google.com/policies/privacy/"),
    "atlassian_incl_trello_bitbucket/customer_agreement.txt": ("id", 318),
    "10minutemail/faq.txt": (None, None),
}


def norm(s: object) -> str:
    return " ".join(str(s or "").lower().split())


def day(ts: str | None) -> str | None:
    return ts[:10] if ts else None


def main() -> int:
    svc = json.loads((SPLIT / "services.json").read_text())
    services = svc["services"]
    M = json.loads((D / "MANIFEST_v4.json").read_text())
    raw = {}
    for f in sorted(RAW.glob("*.json")):
        r = json.loads(f.read_text())
        raw.setdefault(norm(r["name"]), {**r, "_file": str(f)})
    split = pd.read_parquet(SPLIT / "test.parquet")
    dir2svc = {}
    for d in M["documents"]:
        if d.get("service"):
            dir2svc[d["service_dir"]] = d["service"]
    index = build_scraped_index(D / "scraped")
    for s in services:
        dir2svc.setdefault(find_scraped_dir(s, D / "scraped", index).name, s)

    rows = []
    for d in sorted((d for d in M["documents"] if d.get("in_loader_path")),
                    key=lambda d: (d["service_dir"], d["file"])):
        key = f"{d['service_dir']}/{d['file']}"
        s = dir2svc[d["service_dir"]]
        if s not in services:
            continue
        rs = raw[norm(s)]
        lines = (D / "scraped" / key).read_text(errors="replace").splitlines()
        if "v3_manifest" in d:
            m = d["v3_manifest"]
            kind = "v3 csv (ToS;DR documents CSV text)" if m["source"] == "csv" else \
                   "v3 aiohttp (live fetch)"
            fdate, ffield = m["scraped_at"], f"data/scraped/manifest.jsonl line {m['line']} scraped_at"
            url, name = m["doc_url"], m["doc_name"]
            cands = [x for x in rs["documents"] if x["url"] == url]
            how = "exact url"
            if len(cands) > 1:   # several ToS;DR records share the URL: narrow by name
                byname = [x for x in cands if norm(x["name"]) == norm(name)]
                if byname:
                    cands, how = byname, "exact url + name"
            if not cands:
                cands = [x for x in rs["documents"] if norm(x["name"]) == norm(name)]
                how = "name"
        else:
            kind = "v4 scrape.py (live fetch)"
            fdate, ffield = d["fetched_at_utc"], "MANIFEST_v4.json fetched_at_utc (FETCH_LOG.md)"
            url, name = d["final_url"], d["doc_name"]
            mode, val = V4_TOSDR_DOC[key]
            cands = ([x for x in rs["documents"] if x["url"] == val] if mode == "url" else
                     [x for x in rs["documents"] if x["id"] == val] if mode == "id" else [])
            how = f"by {mode}" if mode else None
        tdocs = [{"id": x["id"], "name": x["name"], "url": x["url"],
                  "created_at": x["created_at"], "updated_at": x["updated_at"],
                  "matched_by": how} for x in cands]
        it = []
        for ln, ex, what in IN_TEXT.get(key, []):
            assert ex in lines[ln - 1], (key, ln, ex, lines[ln - 1][:200])
            it.append({"line": ln, "verbatim": ex, "kind": what})
        primary = it[0] if it else None
        # claim
        if kind.startswith("v3 csv"):
            claim = ("ToS;DR's stored copy of the text (documents CSV, ingested "
                     f"{day(fdate)}); ToS;DR's crawl date is not on disk")
            if len(tdocs) == 1:
                claim += (f"; the ToS;DR document record was last updated {day(tdocs[0]['updated_at'])}"
                          " (field meaning undocumented, not shown to be the crawl date)")
            elif tdocs:
                claim += (f"; {len(tdocs)} ToS;DR document records match (updated "
                          + ", ".join(day(x["updated_at"]) for x in tdocs)
                          + "), so the record date is ambiguous")
        else:
            claim = f"Text as served at {url} when fetched live on {day(fdate)}"
        if primary:
            claim += f"; the text itself says \"{primary['verbatim']}\" (line {primary['line']})"
        else:
            claim += "; the text states no date of its own"
        rows.append({"service": s, "file": key, "doc_name": name, "url": url,
                     "source_kind": kind, "fetch_or_ingest_date": fdate,
                     "fetch_or_ingest_date_field": ffield,
                     "fetch_or_ingest_date_meaning": ("ingest time of the CSV text, not a crawl date"
                                                      if kind.startswith("v3 csv") else
                                                      "UTC time of the live fetch"),
                     "tosdr_document": tdocs, "in_text_dates": it, "claim": claim})

    svc_rows = []
    for s in services:
        rs = raw[norm(s)]
        ids = {int(json.loads(e)["point_id"]) if isinstance(e, str) else int(e["point_id"])
               for e in split[split.service_name.map(norm) == norm(s)].extra}
        pts = [p for p in rs["points"] if p["id"] in ids]
        c = sorted(p["created_at"] for p in pts if p.get("created_at"))
        u = sorted(p["updated_at"] for p in pts if p.get("updated_at"))
        svc_rows.append({"service": s, "raw_file": rs["_file"], "points_in_split": len(ids),
                         "points_found_in_raw": len(pts),
                         "point_created_at_min": c[0] if c else None,
                         "point_created_at_max": c[-1] if c else None,
                         "point_updated_at_min": u[0] if u else None,
                         "point_updated_at_max": u[-1] if u else None,
                         "service_updated_at": rs.get("updated_at")})

    out = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "by": "scripts/build_v4_document_dates.py", "documents": rows, "services": svc_rows}
    (D / "document_dates.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    write_md(out)
    return 0


def write_md(out: dict) -> None:
    rows, svc_rows = out["documents"], out["services"]
    kinds = {}
    for r in rows:
        k = r["source_kind"]
        kinds.setdefault(k, [0, 0, 0])
        kinds[k][0] += 1
        kinds[k][1] += bool(r["in_text_dates"])
        kinds[k][2] += bool(r["tosdr_document"])
    L = ["# DOCUMENT_DATES (v4, 25 services)", "",
         f"Generated {out['generated']} by `scripts/build_v4_document_dates.py`; machine-readable copy `document_dates.json`. "
         "One row per document in the v4 loader path (`MANIFEST_v4.json`, `in_loader_path`).", "",
         "## What kind of date each column is", "",
         "- **Fetch / ingest date.** For `aiohttp` and v4 fetches, the UTC time the page was fetched live; the text is the page as served then. "
         "For `csv` documents it is only the time `scripts/ingest_tosdr_csv.py` copied the text out of the ToS;DR documents CSV (line 282 stamps `time.gmtime()`); "
         "the CSV (`data/tosdr_documents/documents.csv`) is not on disk, and the ingest reads only `service_id`, `name`, `url`, `text` from it, so no crawl date was carried over.",
         "- **ToS;DR document record dates.** `documents[].created_at` / `updated_at` in `data/raw/tosdr_services/<id>.json`, matched by exact URL, then by name. "
         "The ToS;DR API documentation fetched for v4 (`rubric_sources/text_7.txt`, schema `DocumentReference`) lists these fields with no definition, "
         "so they are dates of the ToS;DR database record. They are not shown to be the date ToS;DR crawled the text, and they say nothing about which version a live fetch got.",
         "- **In-text date.** A date the document states about itself, quoted verbatim with its line number in the stored file. Lines were found by a regex scan and chosen by hand; "
         "the script asserts each quote is on its line. A blank means the scan found no self-date (law citations, copyright footers and similar are not counted).",
         "", "## Counts", "",
         "| Source kind | Documents | With an in-text date | Matched to a ToS;DR document record |", "|---|---:|---:|---:|"]
    for k, (n, a, b) in sorted(kinds.items()):
        L.append(f"| {k} | {n} | {a} | {b} |")
    L.append(f"| **total** | **{len(rows)}** | **{sum(v[1] for v in kinds.values())}** | **{sum(v[2] for v in kinds.values())}** |")
    csv_up = collections.Counter(day(r["tosdr_document"][0]["updated_at"]) for r in rows
                                 if r["source_kind"].startswith("v3 csv") and len(r["tosdr_document"]) == 1)
    L += ["", "ToS;DR record `updated_at` of the csv documents with one matching record: "
          + ", ".join(f"{k} ({v})" for k, v in sorted(csv_up.items()))
          + ". Most fall on a few calendar days, which looks like bulk database operations rather "
            "than per-document crawls; this is an observation, not a documented fact."]
    L += ["", "## Documents", "",
          "| Service | File | Source kind | Fetch / ingest (UTC) | ToS;DR doc record (id: created / updated) | In-text date (verbatim, line) | What can be claimed |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        td = "; ".join(f"{x['id']}: {day(x['created_at'])} / {day(x['updated_at'])}" for x in r["tosdr_document"]) or "none"
        it = "<br>".join(f"\"{x['verbatim']}\" (l.{x['line']}; {x['kind']})" for x in r["in_text_dates"]) or ""
        L.append(f"| {r['service']} | {r['file']} | {r['source_kind']} | {r['fetch_or_ingest_date']} | {td} | {it} | {r['claim']} |")
    L += ["", "## ToS;DR points per service: creation and last-update range", "",
          "From `points[].created_at` / `updated_at` in the raw record, over the points of the service in `splits/v4_25/test.parquet`.", "",
          "| Service | Points in split | Found in raw | created_at min | created_at max | updated_at min | updated_at max |", "|---|---:|---:|---|---|---|---|"]
    for s in svc_rows:
        L.append(f"| {s['service']} | {s['points_in_split']} | {s['points_found_in_raw']} | {day(s['point_created_at_min'])} | {day(s['point_created_at_max'])} | {day(s['point_updated_at_min'])} | {day(s['point_updated_at_max'])} |")
    (D / "DOCUMENT_DATES.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
