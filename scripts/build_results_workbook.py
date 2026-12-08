#!/usr/bin/env python3
"""Build one Excel workbook of the v4 results for the author's own reading and figures.

    python scripts/build_results_workbook.py

Reads only (writes nothing into a run directory):
    configs/v4/runs_v4.json                           the 29 arms and their run directories
    <run>/findings.jsonl                              findings and their grades
    <run>/gt_match_v2_3/matches.csv                   matcher rule v2.3 matches
    data_v4/splits/v4_25/gt_staleness.csv             the 735 points, grade and document verdict
    results/v4/matcher_only/*.{json,csv}              intervals, kappa, paired, repeats, cross-model
    results/v4/human_review/summary_author_coding.json
    results/v4/rq2/A_reidentification.json            the Gemma-3 27B cross-model cell
    docs/v4/RQ2_MATCHER_ONLY.md, docs/v4/RQ3_MATCHER_ONLY.md   RQ2 and RQ3 tables

Writes results/v4/workbook/v4_results_for_review.xlsx.

Counts are stored once on the sheet "Data (counts)". Every percentage on "1 Arms" and
"2 Model x approach" is an Excel formula over those counts.
Adverse means the grades bad and blocker together.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter as L

REPO = Path(__file__).resolve().parent.parent
V4 = Path("data/evaluation_set")
MO = REPO / "results/v4/matcher_only"
OUT = REPO / "results/v4/workbook/v4_results_for_review.xlsx"
SUB = "gt_match_v2_3"

FONT = "Arial"
F = Font(name=FONT, size=10)
FB = Font(name=FONT, size=10, bold=True)
FH = Font(name=FONT, size=12, bold=True)
FN = Font(name=FONT, size=9, italic=True, color="555555")
HEAD = PatternFill("solid", fgColor="DDE6F0")
GROUP = PatternFill("solid", fgColor="F1F1F1")
THIN = Side(style="thin", color="BBBBBB")
PCT = "0.0%"

CLS = {"good": "good", "neutral": "neutral", "bad": "adverse", "blocker": "adverse"}
C3 = ["adverse", "neutral", "good"]
G4 = ["good", "neutral", "bad", "blocker"]
APPROACHES = [("zero-shot", "zs"), ("RAG", "rag"), ("FT-ToS;DR", "ft-tosdr"), ("FT-aug", "ft-aug"), ("FT-aux", "ft-aux")]


def cell(ws, r, c, v, font=F, fmt=None, fill=None, wrap=False, align=None):
    x = ws.cell(row=r, column=c, value=v)
    x.font = font
    if fmt:
        x.number_format = fmt
    if fill:
        x.fill = fill
    if wrap or align:
        x.alignment = Alignment(wrap_text=wrap, vertical="top", horizontal=align)
    return x


def header(ws, r, names, c0=1):
    for i, n in enumerate(names):
        x = cell(ws, r, c0 + i, n, FB, fill=HEAD, wrap=True, align="center")
        x.border = Border(bottom=THIN)
    ws.row_dimensions[r].height = 44


def widths(ws, first=22, rest=12, n=40):
    ws.column_dimensions["A"].width = first
    for i in range(2, n + 1):
        ws.column_dimensions[L(i)].width = rest


# ---------------------------------------------------------------- counts per arm
def arm_counts():
    reg = json.loads((REPO / "configs/v4/runs_v4.json").read_text())["arms"]
    stats = {a["arm"]: a for a in json.loads((MO / "rq1_arms.json").read_text())["arms"]}
    pts = pd.read_csv(V4 / "gt_staleness.csv")
    pts = pts[pts["verdict"] != "ABSENT"].copy()
    assert len(pts) == 697, len(pts)
    pts["cls"] = pts["polarity"].map(CLS)
    present_ids = set(pts["point_id"])
    pts_by_cls = pts["cls"].value_counts().to_dict()
    pts_by_grade = pts["polarity"].value_counts().to_dict()
    rows, tables = [], {}
    for a in reg:
        run = Path(a["run_dir"])
        fj = [json.loads(l) for l in (run / "findings.jsonl").read_text().splitlines() if l.strip()]
        fcls = {f["finding_id"]: CLS.get(str(f.get("judgment")).lower()) for f in fj}
        m = pd.read_csv(run / SUB / "matches.csv")
        m_all = m[m["decision"] == "match"]
        m = m_all[m_all["point_id"].isin(present_ids)]
        s = stats[a["arm"]]
        r = dict(arm=a["arm"], model=a["model"], approach=a["approach"], hosting=a["hosting"], findings=len(fj))
        for c in C3:
            r[f"f_{c}"] = sum(v == c for v in fcls.values())
        r["f_nograde"] = sum(v is None for v in fcls.values())
        # as in rq1_arms.json: a finding counts as matched if it pairs with any of the 735 points
        mf = set(m_all["finding_id"])
        r["fm"] = len(mf)
        for c in C3:
            r[f"fm_{c}"] = sum(fcls.get(i) == c for i in mf)
        r["pts"] = 697
        for c in C3:
            r[f"pts_{c}"] = int(pts_by_cls[c])
        mp = pts[pts["point_id"].isin(set(m["point_id"]))]
        r["pm"] = len(mp)
        for c in C3:
            r[f"pm_{c}"] = int((mp["cls"] == c).sum())
        g = m[m["finding_grade"].isin(G4) & m["point_grade"].isin(G4)]
        r["pairs"] = len(g)
        t4 = pd.crosstab(g["point_grade"], g["finding_grade"]).reindex(index=G4, columns=G4, fill_value=0)
        r["same4"] = int(sum(t4.loc[x, x] for x in G4))
        t3 = pd.crosstab(g["point_grade"].map(CLS), g["finding_grade"].map(CLS)).reindex(index=C3, columns=C3, fill_value=0)
        for v in C3:
            for mo in C3:
                r[f"v_{v}__m_{mo}"] = int(t3.loc[v, mo])
        r["kappa4"] = s["kappa_four_grades"]
        r["cov_lo"], r["cov_hi"] = s["ci95"]["coverage"]
        r["same4_lo"], r["same4_hi"] = s["ci95"]["exact"]
        r["docs_not_parsed"] = s["health"]["documents_not_parsed"]
        r["cut_at_cap"] = s["health"]["responses_cut_at_output_cap"]
        # the counts here must reproduce the published per-arm file
        assert r["findings"] == s["n_findings"], a["arm"]
        assert r["fm"] == s["findings_matched"], a["arm"]
        assert r["pm"] == s["points_matched"], a["arm"]
        assert r["pairs"] == s["graded_pairs"], a["arm"]
        assert t4.values.tolist() == s["grade_table"]["counts"], a["arm"]
        rows.append(r)
        tables[a["arm"]] = t4
    return rows, tables, pts_by_grade


# ---------------------------------------------------------------- sheets
def sheet_readme(wb, pts_by_grade):
    ws = wb.active
    ws.title = "README"
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 120
    cell(ws, 1, 1, "v4 results workbook", FH)
    lines = [
        ("What this is", "All v4 results in one place, for reading and for making figures. Scoring is matcher rule v2.3 only."),
        ("Reference", f"697 ToS;DR points of 25 services that can be scored (735 minus 38 whose quote is gone). "
                      f"By grade: neutral {pts_by_grade.get('neutral')}, good {pts_by_grade.get('good')}, "
                      f"bad {pts_by_grade.get('bad')}, blocker {pts_by_grade.get('blocker')}."),
        ("Adverse", "The grades bad and blocker together. Neutral and good are kept as they are."),
        ("Finding", "One clause that an arm reports for a service, after Stage B."),
        ("Matched finding", "A finding that the matcher paired with at least one ToS;DR point (any of the 735)."),
        ("Matched share", "Matched findings / all findings of the arm."),
        ("Coverage", "ToS;DR points paired with at least one finding / 697."),
        ("Pair", "One finding paired with one point, both with a grade. One finding can pair with more than one point."),
        ("Same grade (4 grades)", "Pairs where model and volunteers give the same of the four grades / pairs. This is the number in the paper."),
        ("Same class (3 classes)", "The same, after bad and blocker are merged into adverse."),
        ("Volunteer X, model X", "Of the pairs the volunteers graded X, the share the model also graded X (per-class recall)."),
        ("Model X, volunteer X", "Of the pairs the model graded X, the share the volunteers also graded X (per-class precision)."),
        ("Intervals", "95% intervals come from resampling the 25 services 2,000 times (results/v4/matcher_only/rq1_arms.json)."),
        ("Formulas", "Sheets '1 Arms' and '2 Model x approach' are formulas over the sheet 'Data (counts)'. All other sheets are values."),
        ("", ""),
        ("Sheet", "Content"),
        ("1 Arms", "Per arm: findings and their grade mix, matches with ToS;DR by grade, and how the grades of matched pairs compare."),
        ("2 Model x approach", "The same quantities laid out as model (rows) by approach (columns), to compare versions of one model."),
        ("3 Grade tables", "For each arm, the 4 by 4 table of volunteer grade against model grade on matched pairs."),
        ("4 Change vs zero-shot", "Paired differences between arms of the same model, with intervals."),
        ("5 Repeat runs", "The three runs of the four repeated zero-shot arms."),
        ("6 Model vs model", "Findings of one arm matched against findings of another arm."),
        ("7 Per service", "Coverage and matched share for every arm and service."),
        ("8 Hand check", "Our review of the matcher on two runs of Gemma-4 31B."),
        ("9 Run health", "Documents not parsed and responses cut at the output limit, per arm."),
        ("RQ2 ...", "Explainability results, one sheet per test, copied from docs/v4/RQ2_MATCHER_ONLY.md."),
        ("RQ3 ...", "Internal-state results on Gemma-3 27B, one sheet per part, copied from docs/v4/RQ3_MATCHER_ONLY.md."),
        ("Data (counts)", "Raw counts per arm that feed sheets 1 and 2."),
    ]
    for i, (a, b) in enumerate(lines, start=3):
        cell(ws, i, 1, a, FB)
        cell(ws, i, 2, b, F, wrap=True)


def sheet_data(wb, rows):
    ws = wb.create_sheet("Data (counts)")
    cols = list(rows[0].keys())
    header(ws, 1, cols)
    for i, r in enumerate(rows, start=2):
        for j, k in enumerate(cols, start=1):
            cell(ws, i, j, r[k], F, fmt="0.000" if isinstance(r[k], float) else None)
    widths(ws, 18, 11, len(cols))
    ws.freeze_panes = "E2"
    cell(ws, len(rows) + 3, 1, "Counts from findings.jsonl and gt_match_v2_3/matches.csv of each run; kappa and intervals "
         "from results/v4/matcher_only/rq1_arms.json. v_X__m_Y = pairs the volunteers graded X and the model graded Y.", FN)
    return {k: L(j) for j, k in enumerate(cols, start=1)}


def D(col, r):
    return f"'Data (counts)'!${col}${r}"


def arm_table_spec(c):
    """(group, header, formula template with {r} = data row, number format)."""
    d = lambda k: "'Data (counts)'!$%s${r}" % c[k]
    div = lambda a, b: f"=IF({b}=0,\"\",{a}/{b})"
    vrow = lambda v: "+".join(d(f"v_{v}__m_{m}") for m in C3)
    mcol = lambda m: "+".join(d(f"v_{v}__m_{m}") for v in C3)
    same3 = "+".join(d(f"v_{x}__m_{x}") for x in C3)
    spec = [
        ("Findings", "Findings", "=" + d("findings"), "#,##0"),
        ("Findings", "% adverse", div(d("f_adverse"), d("findings")), PCT),
        ("Findings", "% neutral", div(d("f_neutral"), d("findings")), PCT),
        ("Findings", "% good", div(d("f_good"), d("findings")), PCT),
        ("Findings matched with ToS;DR", "Matched findings", "=" + d("fm"), "#,##0"),
        ("Findings matched with ToS;DR", "Matched share", div(d("fm"), d("findings")), PCT),
        ("Findings matched with ToS;DR", "Adverse findings matched", div(d("fm_adverse"), d("f_adverse")), PCT),
        ("Findings matched with ToS;DR", "Neutral findings matched", div(d("fm_neutral"), d("f_neutral")), PCT),
        ("Findings matched with ToS;DR", "Good findings matched", div(d("fm_good"), d("f_good")), PCT),
        ("Grade mix of matched findings", "% adverse", div(d("fm_adverse"), d("fm")), PCT),
        ("Grade mix of matched findings", "% neutral", div(d("fm_neutral"), d("fm")), PCT),
        ("Grade mix of matched findings", "% good", div(d("fm_good"), d("fm")), PCT),
        ("ToS;DR points found (of 697)", "Points found", "=" + d("pm"), "#,##0"),
        ("ToS;DR points found (of 697)", "Coverage", div(d("pm"), d("pts")), PCT),
        ("ToS;DR points found (of 697)", "Adverse points found", div(d("pm_adverse"), d("pts_adverse")), PCT),
        ("ToS;DR points found (of 697)", "Neutral points found", div(d("pm_neutral"), d("pts_neutral")), PCT),
        ("ToS;DR points found (of 697)", "Good points found", div(d("pm_good"), d("pts_good")), PCT),
        ("Grades on matched pairs", "Pairs", "=" + d("pairs"), "#,##0"),
        ("Grades on matched pairs", "Same grade (4 grades)", div(d("same4"), d("pairs")), PCT),
        ("Grades on matched pairs", "Same class (3 classes)", div(f"({same3})", d("pairs")), PCT),
        ("Grades on matched pairs", "Kappa (4 grades)", "=" + d("kappa4"), "0.00"),
        ("Volunteer grade, share the model graded the same", "Volunteer adverse", div(d("v_adverse__m_adverse"), f"({vrow('adverse')})"), PCT),
        ("Volunteer grade, share the model graded the same", "Volunteer neutral", div(d("v_neutral__m_neutral"), f"({vrow('neutral')})"), PCT),
        ("Volunteer grade, share the model graded the same", "Volunteer good", div(d("v_good__m_good"), f"({vrow('good')})"), PCT),
        ("Model grade, share the volunteers graded the same", "Model adverse", div(d("v_adverse__m_adverse"), f"({mcol('adverse')})"), PCT),
        ("Model grade, share the volunteers graded the same", "Model neutral", div(d("v_neutral__m_neutral"), f"({mcol('neutral')})"), PCT),
        ("Model grade, share the volunteers graded the same", "Model good", div(d("v_good__m_good"), f"({mcol('good')})"), PCT),
        ("Where the grades differ", "Volunteer neutral, model adverse", div(d("v_neutral__m_adverse"), f"({vrow('neutral')})"), PCT),
        ("Where the grades differ", "Volunteer good, model adverse", div(d("v_good__m_adverse"), f"({vrow('good')})"), PCT),
        ("Where the grades differ", "Volunteer adverse, model neutral or good",
         div(f"({d('v_adverse__m_neutral')}+{d('v_adverse__m_good')})", f"({vrow('adverse')})"), PCT),
    ]
    return spec


def sheet_arms(wb, rows, c):
    ws = wb.create_sheet("1 Arms")
    spec = arm_table_spec(c)
    cell(ws, 1, 1, "Table 1. Every arm: findings, matches with ToS;DR, and grades of the matched pairs", FH)
    cell(ws, 2, 1, "Adverse = bad + blocker. Percentages are formulas over the sheet 'Data (counts)'. Definitions are on the README sheet.", FN)
    # group row
    g0, start = None, 4
    for j, (g, h, _, _) in enumerate(spec, start=4):
        if g != g0:
            if g0 is not None:
                ws.merge_cells(start_row=3, start_column=start, end_row=3, end_column=j - 1)
            cell(ws, 3, j, g, FB, fill=GROUP, wrap=True, align="center")
            g0, start = g, j
    ws.merge_cells(start_row=3, start_column=start, end_row=3, end_column=3 + len(spec))
    ws.row_dimensions[3].height = 30
    header(ws, 4, ["Arm", "Model", "Approach"] + [h for _, h, _, _ in spec])
    for i, r in enumerate(rows):
        rr, dr = 5 + i, 2 + i
        cell(ws, rr, 1, r["arm"])
        cell(ws, rr, 2, r["model"])
        cell(ws, rr, 3, r["approach"])
        for j, (_, _, f, fmt) in enumerate(spec, start=4):
            cell(ws, rr, j, f.replace("{r}", str(dr)), F, fmt=fmt)
    widths(ws, 16, 11, 3 + len(spec))
    ws.column_dimensions["B"].width = 18
    ws.column_dimensions["C"].width = 11
    ws.freeze_panes = "D5"
    return spec


def sheet_model_by_approach(wb, rows, c):
    ws = wb.create_sheet("2 Model x approach")
    spec = arm_table_spec(c)
    keep = ["Findings|Findings", "Findings|% adverse", "Findings|% neutral", "Findings|% good",
            "Findings matched with ToS;DR|Matched share", "ToS;DR points found (of 697)|Coverage",
            "ToS;DR points found (of 697)|Adverse points found", "ToS;DR points found (of 697)|Neutral points found",
            "ToS;DR points found (of 697)|Good points found",
            "Grades on matched pairs|Pairs", "Grades on matched pairs|Same grade (4 grades)",
            "Grades on matched pairs|Same class (3 classes)",
            "Volunteer grade, share the model graded the same|Volunteer adverse",
            "Volunteer grade, share the model graded the same|Volunteer neutral",
            "Volunteer grade, share the model graded the same|Volunteer good",
            "Where the grades differ|Volunteer neutral, model adverse"]
    by = {f"{g}|{h}": (g, h, f, fmt) for g, h, f, fmt in spec}
    models, seen = [], set()
    for r in rows:
        k = r["arm"].split("-")[0]
        if k not in seen:
            seen.add(k)
            models.append((k, r["model"], r["hosting"]))
    n = len(rows)
    cell(ws, 1, 1, "Table 2. The same model under different approaches", FH)
    cell(ws, 2, 1, "One block per quantity. Rows are models, columns are approaches. Hosted models ran zero-shot only. "
                   "Each cell looks its arm up on 'Data (counts)'.", FN)
    row = 4
    for key in keep:
        g, h, f, fmt = by[key]
        title = h if g == "Findings" and h == "Findings" else f"{g}: {h}"
        cell(ws, row, 1, title, FB, fill=GROUP)
        for j in range(2, 7):
            cell(ws, row, j, None, FB, fill=GROUP)
        row += 1
        header(ws, row, ["Model"] + [a for a, _ in APPROACHES])
        ws.row_dimensions[row].height = 18
        row += 1
        for mk, mname, host in models:
            cell(ws, row, 1, mname)
            for j, (_, suf) in enumerate(APPROACHES, start=2):
                if host != "local" and suf != "zs":
                    continue
                match = f"MATCH(\"{mk}-{suf}\",'Data (counts)'!$A$2:$A${n + 1},0)"
                # rewrite the row-anchored formula as an INDEX over the data column
                ff = re.sub(r"'Data \(counts\)'!\$([A-Z]+)\$\{r\}",
                            lambda m_: f"INDEX('Data (counts)'!${m_.group(1)}$2:${m_.group(1)}${n + 1},{match})", f)
                cell(ws, row, j, ff, F, fmt=fmt)
            row += 1
        row += 1
    widths(ws, 46, 13, 6)


def sheet_grade_tables(wb, rows, tables):
    ws = wb.create_sheet("3 Grade tables")
    cell(ws, 1, 1, "Volunteer grade (rows) against model grade (columns) on matched pairs, per arm", FH)
    cell(ws, 2, 1, "Counts of pairs. The row share is the share of that volunteer grade given each model grade.", FN)
    row = 4
    for r in rows:
        t = tables[r["arm"]]
        cell(ws, row, 1, f"{r['model']}, {r['approach']}  ({r['arm']})", FB, fill=GROUP)
        for j in range(2, 12):
            cell(ws, row, j, None, fill=GROUP)
        row += 1
        header(ws, row, ["Volunteer grade"] + [f"model {g}" for g in G4] + ["pairs"] + [f"% model {g}" for g in G4])
        ws.row_dimensions[row].height = 30
        row += 1
        for g in G4:
            cell(ws, row, 1, g)
            for j, m in enumerate(G4, start=2):
                cell(ws, row, j, int(t.loc[g, m]))
            cell(ws, row, 6, f"=SUM(B{row}:E{row})")
            for j in range(4):
                cell(ws, row, 7 + j, f"=IF($F{row}=0,\"\",{L(2 + j)}{row}/$F{row})", fmt=PCT)
            row += 1
        row += 1
    widths(ws, 34, 12, 11)


def sheet_csv(wb, name, title, note, df, pct_cols=(), first=22):
    ws = wb.create_sheet(name)
    cell(ws, 1, 1, title, FH)
    cell(ws, 2, 1, note, FN)
    header(ws, 4, list(df.columns))
    for i, rec in enumerate(df.itertuples(index=False), start=5):
        for j, v in enumerate(rec, start=1):
            if pd.isna(v) if not isinstance(v, (str, bool)) else False:
                continue
            col = df.columns[j - 1]
            if isinstance(v, bool):
                v = "yes" if v else "no"
            elif hasattr(v, "item"):
                v = v.item()
            fmt = PCT if col in pct_cols else ("0.000" if isinstance(v, float) else None)
            cell(ws, i, j, v, F, fmt=fmt)
    widths(ws, first, 13, len(df.columns))
    ws.freeze_panes = "B5"
    return ws


def sheet_paired(wb):
    d = pd.read_csv(MO / "rq1_paired.csv")
    out = pd.DataFrame({"comparison": d["comparison"], "arm a": d["a"], "arm b": d["b"],
                        "a: model": d["a_model"], "a: approach": d["a_approach"],
                        "b: model": d["b_model"], "b: approach": d["b_approach"]})
    names = {"coverage": "coverage", "matched_share": "matched share", "exact": "same grade (4)",
             "adverse_vs_not": "adverse vs not", "kappa_four_grades": "kappa (4)"}
    pct = []
    for k, n in names.items():
        out[f"{n}: a"] = d[f"{k}_a"]
        out[f"{n}: b"] = d[f"{k}_b"]
        out[f"{n}: b minus a"] = d[f"{k}_diff_b_minus_a"]
        out[f"{n}: low"] = d[f"{k}_lo"]
        out[f"{n}: high"] = d[f"{k}_hi"]
        out[f"{n}: interval excludes zero"] = d[f"{k}_excludes_zero"]
        if k != "kappa_four_grades":
            pct += [f"{n}: a", f"{n}: b", f"{n}: b minus a", f"{n}: low", f"{n}: high"]
    sheet_csv(wb, "4 Change vs zero-shot", "Paired differences between two arms (b minus a)",
              "Same resampled services for both arms. 'low' and 'high' are the 95% interval of the difference. "
              "Source: results/v4/matcher_only/rq1_paired.csv.", out, pct_cols=pct, first=24)


def sheet_second_run(wb):
    d = pd.read_csv(MO / "second_run_moe_ft_aux.csv")
    sheet_csv(wb, "5b Second run MoE FT-aux", "Gemma-4 26B-MoE FT-aux: the first run and a second run with identical settings",
              "The first run is the one in the tables. In both runs the model repeated training labels up to the output cap on long documents. "
              "Source: results/v4/matcher_only/second_run_moe_ft_aux.csv.", d,
              pct_cols=["coverage", "matched_share", "same_grade", "same_grade_if_always_most_common_grade"])


def sheet_repeats(wb):
    d = pd.read_csv(MO / "rq1_repeats.csv")
    pct = [c for c in d.columns if c not in ("arm", "model", "quantity")]
    ws = sheet_csv(wb, "5 Repeat runs", "Three runs of the same arm with identical settings (temperature 0)",
                   "Each row is one quantity of one arm. Shares are shown as percentages; kappa and counts read as plain numbers. "
                   "Source: results/v4/matcher_only/rq1_repeats.csv.", d)
    for r in range(5, 5 + len(d)):
        q = str(ws.cell(row=r, column=3).value)
        if not any(k in q for k in ("kappa", "n_", "findings", "pairs")):
            for cidx in range(4, 4 + len(pct)):
                ws.cell(row=r, column=cidx).number_format = PCT
        else:
            for cidx in range(4, 4 + len(pct)):
                ws.cell(row=r, column=cidx).number_format = "0.000"


def sheet_cross(wb):
    d = pd.read_csv(MO / "cross_model.csv")
    keep = ["set", "a", "b", "a_model", "a_approach", "b_model", "b_approach", "n_findings_a", "n_findings_b",
            "share_a_matched_in_b", "share_b_matched_in_a", "n_matched_pairs", "n_graded_pairs", "exact",
            "adverse_vs_not", "kappa_four_grades", "a_harsher", "b_harsher"]
    d = d[keep].rename(columns={"exact": "same grade (4)", "adverse_vs_not": "adverse vs not",
                                "kappa_four_grades": "kappa (4)", "share_a_matched_in_b": "share of a's findings matched in b",
                                "share_b_matched_in_a": "share of b's findings matched in a",
                                "a_harsher": "a harsher", "b_harsher": "b harsher"})
    sheet_csv(wb, "6 Model vs model", "Findings of arm a matched against findings of arm b (same matcher, no ToS;DR)",
              "These matches were not checked by hand. Source: results/v4/matcher_only/cross_model.csv.", d,
              pct_cols=["share of a's findings matched in b", "share of b's findings matched in a", "same grade (4)",
                        "adverse vs not", "a harsher", "b harsher"], first=14)


def sheet_service(wb):
    d = pd.read_csv(MO / "rq1_per_service_coverage.csv")
    sheet_csv(wb, "7 Per service", "Coverage and matched share for every arm and service",
              "Source: results/v4/matcher_only/rq1_per_service_coverage.csv.", d,
              pct_cols=["coverage", "matched_share"], first=18)


def sheet_review(wb):
    s = json.loads((REPO / "results/v4/human_review/summary_author_coding.json").read_text())["sets"]
    ws = wb.create_sheet("8 Hand check")
    cell(ws, 1, 1, "Our review of the matcher on two runs of Gemma-4 31B", FH)
    cell(ws, 2, 1, "accept = same clause and same judgment; decline = same clause, different judgment; unsure = not a match. "
                   "Intervals are 95% Wilson intervals. Source: results/v4/human_review/summary_author_coding.json.", FN)
    header(ws, 4, ["Run", "Quantity", "Count", "Out of", "Share", "Low", "High"])
    row = 5
    label = {"A": "Gemma-4 31B, FT-ToS;DR", "B": "Gemma-4 31B, zero-shot"}

    def put(run, q, o):
        nonlocal row
        cell(ws, row, 1, run)
        cell(ws, row, 2, q)
        cell(ws, row, 3, o["k"])
        cell(ws, row, 4, o["n"])
        cell(ws, row, 5, f"=C{row}/D{row}", fmt=PCT)
        cell(ws, row, 6, o["lo"], fmt=PCT)
        cell(ws, row, 7, o["hi"], fmt=PCT)
        row += 1

    for k in ("A", "B"):
        m = s[k]["matches"]
        for q in ("accept", "decline", "unsure"):
            put(label[k], f"matches reviewed: {q}", {"k": m[q], "n": m["n_cards"], "lo": None, "hi": None})
        put(label[k], "matches that are right (accept + decline)", m["real_match"])
        put(label[k], "right matches with the same judgment", m["same_judgment_among_real"])
        put(label[k], "right matches with the same grade label", m["same_grade_label_among_real"])
        for t, name in (("1", "shared passage"), ("2", "shared claim, same document"), ("3", "shared claim, other document")):
            if t in m["by_tier"]:
                put(label[k], f"right matches, {name}", m["by_tier"][t])
        ms = s[k]["missed"]
        cand = [v for v in ms.values() if isinstance(v, dict) and {"k", "n", "lo", "hi"} <= set(v)]
        if cand:
            put(label[k], "unmatched points sampled: a finding on a similar topic in a different clause", cand[0])
        row += 1
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 70
    for cidx in range(3, 8):
        ws.column_dimensions[L(cidx)].width = 11


def sheet_health(wb, rows):
    stats = {a["arm"]: a for a in json.loads((MO / "rq1_arms.json").read_text())["arms"]}
    ws = wb.create_sheet("9 Run health")
    cell(ws, 1, 1, "Documents not parsed and responses cut at the output limit, per arm (73 documents)", FH)
    cell(ws, 2, 1, "Source: stage_a_report.json and stage_b_report.json of each run, as collected in rq1_arms.json.", FN)
    keys = ["documents", "documents_not_parsed", "responses_cut_at_output_cap", "partial_documents", "blocked_responses",
            "stage_b_calls", "stage_b_calls_cut_at_output_cap", "stage_b_passes_not_parsed"]
    header(ws, 4, ["Arm", "Model", "Approach"] + [k.replace("_", " ") for k in keys])
    for i, r in enumerate(rows, start=5):
        h = stats[r["arm"]]["health"]
        cell(ws, i, 1, r["arm"])
        cell(ws, i, 2, r["model"])
        cell(ws, i, 3, r["approach"])
        for j, k in enumerate(keys, start=4):
            cell(ws, i, j, h.get(k))
    widths(ws, 16, 14, 11)
    ws.column_dimensions["B"].width = 18


# ---------------------------------------------------------------- markdown sections to sheets
NUM = re.compile(r"^[+-]?\d+(\.\d+)?$")
PC = re.compile(r"^[+-]?\d+(\.\d+)?%$")


def conv(s):
    s = s.strip()
    if PC.match(s):
        return float(s[:-1]) / 100, PCT
    if NUM.match(s.replace(",", "")) and not s.startswith("0") or s in ("0",) or re.match(r"^[+-]?0\.\d+$", s):
        t = s.replace(",", "")
        return (float(t) if "." in t else int(t)), ("0.000" if "." in t and len(t.split(".")[1]) > 2 else None)
    return s, None


IV = re.compile(r"^([+-]?\d+(?:\.\d+)?)(%?)\s*\[([+-]?\d+(?:\.\d+)?),\s*([+-]?\d+(?:\.\d+)?)\]$")
IV2 = re.compile(r"^\[([+-]?\d+(?:\.\d+)?),\s*([+-]?\d+(?:\.\d+)?)\]$")


def clean(s):
    return (s.strip().replace("**", "").replace("`", "").replace("Gemma-4 E2B", "Gemma-4 2B")
            .replace("Gemma-4 E4B", "Gemma-4 4B"))


def expand_table(tab):
    """Split cells written as 'value [low, high]' into three numeric columns, so they can be plotted."""
    head, body = tab[0], tab[1:]
    n = max(len(r) for r in tab)
    head = head + [""] * (n - len(head))
    body = [r + [""] * (n - len(r)) for r in body]
    out_head, cols = [], []
    for j in range(n):
        cells = [clean(r[j]) for r in body]
        if any(IV.match(c) for c in cells):
            out_head += [clean(head[j]), "low", "high"]
            col = []
            for c in cells:
                m = IV.match(c)
                if m:
                    k = 100.0 if m.group(2) else 1.0
                    fmt = PCT if m.group(2) else None
                    col.append([(round(float(m.group(i)) / k, 6), fmt) for i in (1, 3, 4)])
                else:
                    col.append([conv(c), ("", None), ("", None)])
            cols.append(col)
        elif any(IV2.match(c) for c in cells):
            out_head += [clean(head[j]) + ": low", "high"]
            col = []
            for c in cells:
                m = IV2.match(c)
                col.append([(float(m.group(1)), None), (float(m.group(2)), None)] if m else [conv(c), ("", None)])
            cols.append(col)
        else:
            out_head.append(clean(head[j]))
            cols.append([[conv(c)] for c in cells])
    rows = [[x for col in cols for x in col[i]] for i in range(len(body))]
    return out_head, rows


def sheet_md(wb, name, title, md_lines, extra=None):
    ws = wb.create_sheet(name)
    cell(ws, 1, 1, title, FH)
    row, maxc, tab = 3, 1, []

    def flush():
        nonlocal row, maxc, tab
        if not tab:
            return
        head, rows_ = expand_table(tab)
        header(ws, row, head)
        ws.row_dimensions[row].height = 32
        row += 1
        for r in rows_:
            for j, (v, fmt) in enumerate(r, start=1):
                if v != "":
                    cell(ws, row, j, v, F, fmt=fmt)
            row += 1
        maxc = max(maxc, len(head))
        row += 1
        tab = []

    for ln in md_lines:
        ln = ln.rstrip("\n")
        if ln.startswith("|"):
            parts = ln.strip().strip("|").split("|")
            if all(set(p.strip()) <= set("-: ") for p in parts):
                continue
            tab.append(parts)
            continue
        flush()
        if not ln.strip():
            continue
        if ln.startswith("#"):
            row += 1
            cell(ws, row, 1, clean(ln.lstrip("# ")), FB, fill=GROUP)
            row += 1
        else:
            cell(ws, row, 1, clean(ln), F)
            row += 1
    flush()
    if extra:
        row += 2
        extra(ws, row)
    widths(ws, 30, 15, max(maxc, 8))


def md_section(lines, start_pat, stop_pats):
    out, on = [], False
    for ln in lines:
        if not on and re.match(start_pat, ln):
            on = True
        elif on and any(re.match(p, ln) for p in stop_pats):
            break
        if on:
            out.append(ln)
    assert out, start_pat
    return out


def g327b_extra(ws, row):
    c = json.loads((REPO / "results/v4/rq2/A_reidentification.json").read_text())["controls"]["g327b-zs"]
    cell(ws, row, 1, "Added after the document was written: the cross-model control for Gemma-3 27B "
                     "(Gemma-4 31B answers). Source: results/v4/rq2/A_reidentification.json, controls.g327b-zs.", FB, fill=GROUP)
    row += 1
    header(ws, row, ["arm", "protocol", "control", "n", "Gemma-3 27B exact, same items", "other model exact", "low", "high",
                     "other model same passage", "low", "high"])
    row += 1
    for p in ("a", "b"):
        x = c[p]["cross_31b-zs"]
        vals = ["Gemma-3 27B", p, "other model (Gemma-4 31B)", x["n"], x["model_eq_any_same_items"], x["eq_any"]["estimate"],
                *x["eq_any"]["ci95"], x["span"]["estimate"], *x["span"]["ci95"]]
        for j, v in enumerate(vals, start=1):
            cell(ws, row, j, v, F, fmt=PCT if isinstance(v, float) else None)
        row += 1


def main():
    rows, tables, pts_by_grade = arm_counts()
    wb = Workbook()
    sheet_readme(wb, pts_by_grade)
    cols = None
    # the data sheet is created last in tab order but its column letters are needed first
    ws_data_cols = {k: L(j) for j, k in enumerate(rows[0].keys(), start=1)}
    sheet_arms(wb, rows, ws_data_cols)
    sheet_model_by_approach(wb, rows, ws_data_cols)
    sheet_grade_tables(wb, rows, tables)
    sheet_paired(wb)
    sheet_repeats(wb)
    sheet_second_run(wb)
    sheet_cross(wb)
    sheet_service(wb)
    sheet_review(wb)
    sheet_health(wb, rows)
    q2 = (REPO / "docs/v4/RQ2_MATCHER_ONLY.md").read_text().splitlines()
    q3 = (REPO / "docs/v4/RQ3_MATCHER_ONLY.md").read_text().splitlines()
    sheet_md(wb, "RQ2 A sentence", "RQ2, test 1: naming the sentence again", md_section(q2, r"^## Module A", [r"^## "]), g327b_extra)
    sheet_md(wb, "RQ2 B challenge", "RQ2, test 2: challenging the grade", md_section(q2, r"^## Module B", [r"^## "]))
    sheet_md(wb, "RQ2 D repeat", "RQ2, test 3: repeating the run", md_section(q2, r"^## Module D", [r"^## "]))
    sheet_md(wb, "RQ2 E case", "RQ2, test 4: naming the ToS;DR case", md_section(q2, r"^## Module E", [r"^## "]))
    sheet_md(wb, "RQ3 setup", "RQ3: setup and the autoencoder check", md_section(q3, r"^## Setup", [r"^## F\."]))
    sheet_md(wb, "RQ3 F probes", "RQ3, part F: probes", md_section(q3, r"^## F\.", [r"^## "]))
    sheet_md(wb, "RQ3 G features", "RQ3, part G: Gemma Scope features", md_section(q3, r"^## G\.", [r"^## "]))
    sheet_md(wb, "RQ3 H trace", "RQ3, part H: tracing the grade to the text", md_section(q3, r"^## H\.", [r"^## "]))
    sheet_md(wb, "RQ3 I fine-tune", "RQ3, part I: what fine-tuning changes", md_section(q3, r"^## I\.", [r"^## "]))
    sheet_md(wb, "RQ3 J missed", "RQ3, part J: clauses seen but not reported", md_section(q3, r"^## J\.", [r"^## "]))
    sheet_md(wb, "RQ3 summary", "RQ3: summary", md_section(q3, r"^## Summary", [r"^## "]))
    sheet_data(wb, rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print("wrote", OUT, "sheets:", len(wb.sheetnames))


if __name__ == "__main__":
    main()
