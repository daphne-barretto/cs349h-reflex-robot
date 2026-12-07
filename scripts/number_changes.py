"""Every reported value that changed since the tables of Nov 14, 2026 -> docs/results/number_changes.md.

    python scripts/number_changes.py

The tables as they stood on Nov 14 are kept in docs/results/nov14/. This script compares them, cell by cell, with
the same files as they are now (docs/results/wr4_tables.md, val_selection.md, paired_stats.md, derisk.md and the
LaTeX tables under docs/results/paper/), and lists every cell that differs with its old value and its new value.

What changed between the two states:
  * the run directories of Nov 14 were not kept; every sweep that existed on Nov 14 was run again from its
    committed definition and seeds (docs/results/manifest.md): trained where the sweep trains, evaluated only where
    it holds hand or digital designs or evaluates saved circuits. A sweep reproduces when every per-seed value it
    contributes to these tables is identical to the printed precision, or differs in rounding only (next point).
    The sweeps in ADDED_AFTER were first run after Nov 14 and have no earlier value;
  * wr4_tables.py and val_select.py round every value once, from the exact value in the run's metrics.json. On
    Nov 14 they read runs.csv, which keeps four significant digits, and rounded that value again to the printed
    precision, which could move the last printed digit by one. This script writes both documents once more, into
    a temporary directory (the two files under docs/results are only read), from the current runs with every
    value rounded to four significant digits first, as on Nov 14 (nov14_rounding). A cell that differs from
    Nov 14, and is identical to it when written that way, differs in rounding only: it is listed with that
    reason and does not count against its sweep;
  * the seed means of the E3 figure count a seed with no valid encounter as success 0 (they left such a seed out
    before); the tables always counted it as 0. The figure points are computed here from the current runs under
    both rules (the Nov 14 figure files are not read);
  * apart from this rounding, the scripts that write these tables compute the same values as on Nov 14:
    paired_stats.py and derisk_table.py are unchanged, and paper_figures.py changed in the layout, axis limits and
    counting rule of the E3 figure, in the column layout of the hand-designed rows of tab_validity.tex (see
    nov14_layout), and stops with an error where it used to print a marker.

The comparison covers these ten files and the E3 figure. The older result documents listed in
docs/results/manifest.md are kept as they were and are not compared here.

A cell that holds an interval "x (a to b)" changes verdict when 0 was outside the old interval and is inside the
new one, or the reverse; such cells are listed first. Sweeps that do not reproduce are listed first as well.

Which cells a sweep stands behind is measured, not typed: `wr4_tables.py` is run once per sweep with that sweep's
runs left out (its own run directory and its rows in every re-evaluation), and the cells that change are the
sweep's cells. Rows of `val_selection.md` name their source sweep, and the headings of `paired_stats.md` name the
two sweeps they compare. The last section lists every sweep of the pipeline with the number of its cells in these
three files, how many of them had a value on Nov 14, and how many of those differ in rounding only and how many
in value; the cells of `derisk.md` and of the LaTeX tables are compared but not attributed to a sweep.
"""

import contextlib
import io
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

NEW = Path("docs/results")
OLD = NEW / "nov14"
OUT = NEW / "number_changes.md"
MD_FILES = ("wr4_tables.md", "val_selection.md", "paired_stats.md", "derisk.md")
TEX_FILES = ("paper/tab_validity.tex", "paper/tab_t2.tex", "paper/tab_t2_full.tex", "paper/tab_e2.tex", "paper/tab_e4.tex",
             "paper/tab_selected.tex")
LABEL_COLUMNS = {"arm", "controller", "circuit", "metric", "mismatch", "noise", "bits", "k", "seed", "setting", "source sweep",
                 "variant"}
ADDED_AFTER = ("ledge_P1", "ledge_P2", "ledge_S1", "ledge_S2", "ledge_S3", "ledge_Ht", "bump_Ht")   # first run after Nov 14
INTERVAL = re.compile(r"([+\-−]?\d+(?:\.\d+)?)\s*\(\s*([+\-−]?\d+(?:\.\d+)?)\s*(?:to|,)\s*([+\-−]?\d+(?:\.\d+)?)\s*\)")

def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def md_tables(text):
    """{(heading, table index under that heading): (header cells, [row cells, ...])}."""
    out, heading, idx, cur = {}, "(top)", 0, None
    for line in text.split("\n"):
        if line.startswith("#"):
            heading, idx, cur = line.lstrip("#").strip(), 0, None
        elif line.startswith("|"):
            cells = split_row(line)
            if cur is None:
                cur = (cells, [])
                out[(heading, idx)] = cur
                idx += 1
            elif not all(set(c) <= set("-: ") for c in cells):
                cur[1].append(cells)
        else:
            cur = None
    return out


def tex_tables(text):
    """One table per file: header = the row before \\midrule, rows keyed by their first cell (carried down when empty)."""
    rows = [[c.strip() for c in l.rstrip().rstrip("\\").split("&")] for l in text.split("\n") if "&" in l and l.rstrip().endswith("\\\\")]
    if not rows:
        return {}
    header, body, last = rows[0], [], ""
    for r in rows[1:]:
        if r[0] == "":
            r = [last] + r[1:]
        else:
            last = r[0]
        body.append(r)
    return {("table", 0): (["arm"] + header[1:], body)}


def columns(header, width):
    """One name per column; a name that occurs again in the header gets its occurrence number."""
    out, seen = [], {}
    for i in range(max(width, len(header))):
        h = header[i] if i < len(header) else f"column {i + 1}"
        seen[h] = seen.get(h, 0) + 1
        out.append(h if seen[h] == 1 else f"{h} ({seen[h]})")
    return out


def table_name(key):
    """The heading of a table; the second and later tables under one heading get their number."""
    return key[0] if key[1] == 0 else f"{key[0]} (table {key[1] + 1})"


def keyed(header, rows):
    lab = [i for i, h in enumerate(header) if h.lower() in LABEL_COLUMNS] or [0]
    out, seen = {}, {}
    for r in rows:
        key = tuple(r[i] if i < len(r) else "" for i in lab)
        seen[key] = seen.get(key, 0) + 1
        out[key + ((seen[key],) if seen[key] > 1 else ())] = r
    return lab, out


def verdict_change(old, new):
    a, b = INTERVAL.search(old.replace("−", "-")), INTERVAL.search(new.replace("−", "-"))
    if not a or not b:
        return False
    out_ = lambda m: float(m.group(2)) > 0 or float(m.group(3)) < 0
    return out_(a) != out_(b)


def last_digit_only(old, new):
    """True when the two cells hold the same numbers, except for values that differ by one unit in their last printed digit."""
    a, b = re.findall(r"\d+(?:\.\d+)?", old), re.findall(r"\d+(?:\.\d+)?", new)
    if len(a) != len(b) or re.sub(r"\d+(?:\.\d+)?", "#", old) != re.sub(r"\d+(?:\.\d+)?", "#", new):
        return False
    step = lambda x: 10.0 ** -len(x.partition(".")[2])
    return all(x == y or (len(x.partition(".")[2]) == len(y.partition(".")[2]) and abs(abs(float(x) - float(y)) - step(x)) < 1e-9)
               for x, y in zip(a, b))


RELAID = {}          # file -> number of Nov 14 rows read in the current column layout


def nov14_layout(name, text):
    """The Nov 14 `tab_validity.tex` wrote the memory type of the hand-designed rows inside the first cell, "name (memory)",
    which gave these rows three cells under four column names. The table now has the memory type in its own column.
    The Nov 14 rows are read in that layout, so that every value is compared in its column."""
    if name != "paper/tab_validity.tex":
        return text
    out = []
    for line in text.split("\n"):
        if line.count("&") == 2 and line.rstrip().endswith("\\\\"):
            line, n = re.subn(r"^(.*) \(([^()&]*)\) & ", r"\1 & \2 & ", line)
            RELAID[name] = RELAID.get(name, 0) + n
        out.append(line)
    return "\n".join(out)


def compare_file(name):
    """[(heading, row label, column, old, new)] plus structural notes (rows or tables present on one side only)."""
    parse = tex_tables if name.endswith(".tex") else md_tables
    old_t, new_t = parse(nov14_layout(name, (OLD / name).read_text())), parse((NEW / name).read_text())
    diffs, notes, n_cells = [], [], 0
    for key in sorted(set(old_t) | set(new_t), key=str):
        if key not in old_t or key not in new_t:
            notes.append(f"table under \"{key[0]}\" is only in the {'new' if key in new_t else 'Nov 14'} file")
            continue
        (ho, ro), (hn, rn) = old_t[key], new_t[key]
        lab, ko = keyed(ho, ro)
        _, kn = keyed(hn, rn)
        for rk in list(ko) + [k for k in kn if k not in ko]:
            label = " / ".join(map(str, rk))
            if rk not in ko or rk not in kn:
                notes.append(f"\"{table_name(key)}\": row \"{label}\" is only in the {'new' if rk in kn else 'Nov 14'} file")
                continue
            width = max(len(ko[rk]), len(kn[rk]))
            cols = columns(hn, width)
            for i in range(width):
                if i in lab:
                    continue
                a = ko[rk][i] if i < len(ko[rk]) else ""
                b = kn[rk][i] if i < len(kn[rk]) else ""
                n_cells += 1
                if a != b:
                    diffs.append((table_name(key), label, cols[i], a, b))
    return diffs, notes, n_cells


def cell_map(tables):
    """{(heading, row label, column): value} over the cells of parsed tables that are not labels."""
    out = {}
    for key, (header, rows) in tables.items():
        lab, k = keyed(header, rows)
        for rk, r in k.items():
            cols = columns(header, len(r))
            for i, c in enumerate(r):
                if i not in lab:
                    out[(table_name(key), " / ".join(map(str, rk)), cols[i])] = c
    return out


def written_with(module, rows, *args):
    """The cells of the document that `module` (wr4_tables or val_select) writes when it reads its runs through `rows`."""
    real_rows, real_out = module.rows, module.OUT
    with tempfile.TemporaryDirectory() as tmp:
        module.rows, module.OUT = rows, Path(tmp) / "tables.md"
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                module.main(*args)
            return cell_map(md_tables(module.OUT.read_text()))
        finally:
            module.rows, module.OUT = real_rows, real_out


def four_digits(rows):
    """Rows as the scripts of Nov 14 read them from `runs.csv`: every value rounded to four significant digits."""
    return [{k: float(f"{v:.4g}") if isinstance(v, float) else v for k, v in r.items()} for r in rows]


def nov14_rounding():
    """{file: {(heading, row label, column): value}} for `wr4_tables.md` and `val_selection.md`, written from the current
    runs the way they were written on Nov 14: every value rounded to four significant digits, then rounded again to the
    printed precision."""
    import val_select as vs
    import wr4_tables as wt
    report = next(s["report"] for s in json.loads(Path("configs/paper.json").read_text())["steps"]
                  if "scripts/val_select.py" in s.get("report", []))
    val_dirs = report[report.index("scripts/val_select.py") + 1:]
    wt_rows, vs_rows = wt.rows, vs.rows
    return {"wr4_tables.md": written_with(wt, lambda sweep: four_digits(wt_rows(sweep))),
            "val_selection.md": written_with(vs, lambda sweep_dir: four_digits(vs_rows(sweep_dir)), val_dirs)}


def sweep_cells():
    """(sweeps of the pipeline in order, {sweep: {(file, heading, row label, column)}}): the cells each sweep stands behind."""
    import wr4_tables as wt
    pipeline = [Path(s["sweep"]).stem for s in json.loads(Path("configs/paper.json").read_text())["steps"] if "sweep" in s]
    real_rows, cache = wt.rows, {}

    def render(hidden=None):
        def rows(s):
            if s not in cache:
                cache[s] = real_rows(s)
            return [] if s == hidden else [r for r in cache[s] if hidden is None or not r["run"].startswith(hidden + "__")]
        return written_with(wt, rows)

    full = render()
    owned = {}
    for s in pipeline:
        left_out = render(s)
        owned[s] = {("wr4_tables.md",) + k for k, v in full.items() if left_out.get(k) != v}
    for (heading, label, col) in cell_map(md_tables((NEW / "val_selection.md").read_text())):
        if label.split(" / ")[0] in owned:
            owned[label.split(" / ")[0]].add(("val_selection.md", heading, label, col))
    for (heading, label, col) in cell_map(md_tables((NEW / "paired_stats.md").read_text())):
        for s in re.findall(r"`(\w+)`", heading):
            if s in owned:
                owned[s].add(("paired_stats.md", heading, label, col))
    return pipeline, owned


def starts_from(pipeline):
    """{sweep: sweeps of the pipeline whose definition starts from its circuits}."""
    out = {s: [] for s in pipeline}
    for x in pipeline:
        text = Path(f"configs/sweeps/{x}.json").read_text()
        for s in pipeline:
            if s != x and f"runs/{s}/" in text:
                out[s].append(x)
    return out


def figure_e3_changes():
    """[(panel, series, noise, mismatch, old mean ± error, new mean ± error, seeds)] for the E3 figure's success panels."""
    import paper_figures as pf
    data = {}
    for flag in (False, True):
        pf.ZERO_FOR_NO_ENCOUNTER = flag
        C, C2, C4 = pf.rows("runs/ledge_C"), pf.rows("runs/ledge_C2"), pf.rows("runs/ledge_C4")
        for series, R, variants in (("hand analog timer (B1)", C, ("A1", "A1n")), ("trained at that setting", C2, ("T1", "T1n")),
                                    ("trained ideally (B2)", C4, ("T1d", "T1dn"))):
            for v in variants:
                for (noise, m), (mean, err, n) in pf.cells(R, v, "encounter_success", False).items():
                    data.setdefault((series, noise, m), {})[flag] = (mean, err, n)
    pf.ZERO_FOR_NO_ENCOUNTER = True
    out = []
    for (series, noise, m), d in sorted(data.items()):
        if False in d and True in d:
            (mo, eo, n), (mn, en, _) = d[False], d[True]
            if not (np.isclose(mo, mn, equal_nan=True) and np.isclose(eo, en, equal_nan=True)):
                out.append(("success", series, noise, m, f"{mo:.3f} ± {eo:.3f}", f"{mn:.3f} ± {en:.3f}", n))
    return out, len(data)


def main():
    all_diffs, all_notes, total = {}, {}, 0
    for name in MD_FILES + TEX_FILES:
        if not (NEW / name).exists() or not (OLD / name).exists():
            all_notes[name] = [f"{name} is missing on one side"]
            continue
        d, notes, n = compare_file(name)
        all_diffs[name], all_notes[name] = d, notes
        total += n
    fig, n_fig = figure_e3_changes()
    n_changed = sum(len(d) for d in all_diffs.values()) + len(fig)
    flips = [(name,) + d for name, ds in all_diffs.items() for d in ds if verdict_change(d[3], d[4])]
    structural = [f"{name}: {n}" for name, ns in all_notes.items() for n in ns]

    # every sweep of the pipeline against its Nov 14 values
    pipeline, owned = sweep_cells()
    children = starts_from(pipeline)
    old_cells = {name: cell_map(md_tables((OLD / name).read_text())) for name in MD_FILES}
    new_cells = {name: cell_map(md_tables((NEW / name).read_text())) for name in MD_FILES}
    # cells that differ from Nov 14 and are identical to it when written from four significant digits, as on Nov 14
    as_nov14 = nov14_rounding()
    rounding = {(name, h, lab, col) for name, ds in all_diffs.items() for h, lab, col, a, _ in ds
                if as_nov14.get(name, {}).get((h, lab, col)) == a}
    differing = {(name, h, lab, col) for name, ds in all_diffs.items() for h, lab, col, _, _ in ds} - rounding
    one_unit = all(last_digit_only(a, b) for name, ds in all_diffs.items() for h, lab, col, a, b in ds if (name, h, lab, col) in rounding)
    n_table = n_changed - len(fig)
    status = {}
    for s in pipeline:
        had = [c for c in owned[s] if old_cells[c[0]].get(c[1:], "") not in ("", "not run")]
        status[s] = (len(owned[s]), len(had), len([c for c in had if c in differing]), len([c for c in had if c in rounding]))
    bad = [s for s in pipeline if status[s][2]]
    assert all(s in status and not status[s][1] for s in ADDED_AFTER), "a sweep listed as first run after Nov 14 has a Nov 14 value"

    def verdict(s):
        n, had, diff, _ = status[s]
        if diff:
            return "**does not reproduce**"
        if had:
            return "reproduces"
        if n:
            return "no Nov 14 value: first run after Nov 14"
        new = "first run after Nov 14; " if s in ADDED_AFTER else ""
        kids = children[s]
        if kids:
            return new + "no cell of its own; starting point of " + ", ".join(
                f"`{k}` ({'does not reproduce' if k in bad else 'reproduces' if status[k][1] else 'see its row'})" for k in kids)
        return new + "no cell in these three files (`manifest.md` names the documents that report it)"

    def owners(name, h, lab, col):
        return [s for s in pipeline if (name, h, lab, col) in owned[s]]

    md = ["# Values that changed since the tables of Nov 14, 2026", "",
          "Generated by `scripts/number_changes.py` (docstring: what is compared and why values can differ). The Nov 14 tables are kept in "
          "`docs/results/nov14/`; the current ones are `wr4_tables.md`, `val_selection.md`, `paired_stats.md`, `derisk.md` and the LaTeX "
          "tables in `paper/`. The comparison covers these ten files and the E3 figure. The older result documents listed in "
          "`manifest.md` are kept as they were and are not compared here; `manifest.md` lists the five text lines edited in two of them.", "",
          "## At a glance", "",
          f"* Cells compared: **{total}** table cells in {len(MD_FILES) + len(TEX_FILES)} files. The **{n_fig}** success points of the E3 "
          "figure were computed from the current runs under the counting rule of Nov 14 and under the current one.",
          f"* Cells and figure points that differ: **{n_changed}** ({n_table} table cells, {len(fig)} figure points).",
          f"* Table cells that differ in rounding only: **{len(rounding)}** of the {n_table} (written from four significant digits as on "
          f"Nov 14, such a cell is identical to its Nov 14 value; it is now rounded once, from the exact value; see \"Table cells that "
          f"differ\"). Table cells that differ in the value itself: **{n_table - len(rounding)}**.",
          f"* Verdict changes (an interval that excluded 0 now includes it, or the reverse): **{len(flips)}**" + (":" if flips else "."),
          ]
    md += [f"  * `{n}`, {h}, {lab}, {col}: {a} → {b}" for n, h, lab, col, a, b in flips]
    md += [f"* Sweeps run again that do not reproduce their Nov 14 values: **{len(bad)}** of {sum(1 for s in pipeline if status[s][1])} "
           "that have a Nov 14 value in `wr4_tables.md`, `val_selection.md` or `paired_stats.md`" + (":" if bad else ".")]
    md += [f"  * `{s}`: {status[s][2]} of {status[s][1]} cells differ" for s in bad]
    md += [f"* Rows or tables present in one state only: **{len(structural)}**" + (":" if structural else ".")]
    md += [f"  * {s}" for s in structural]
    md += [f"* Layout: on Nov 14 the {n} hand-designed rows of `{name}` held the memory type inside the first cell (three cells under four "
           "column names, so success stood under \"memory\" and falls under \"success\"). The table now has the memory type in its own "
           "column; the Nov 14 rows are read in that layout, and their values are among the cells compared above."
           for name, n in RELAID.items() if n]
    md.append("")
    md += ["## Table cells that differ", ""]
    same_scripts = ("`paired_stats.py` and `derisk_table.py` are unchanged, and `paper_figures.py` changed in the layout, axis limits and "
                    "counting rule of `fig_e3`, in the column layout of the hand-designed rows of `tab_validity.tex`, and stops with an "
                    "error where it used to print a marker")
    if n_table == 0:
        md += ["None. Every cell of every compared table is identical to its Nov 14 value: the circuits trained again give the same "
               "per-seed values to the printed precision, and the scripts that write these tables compute the same values as on Nov 14 "
               "(`wr4_tables.py` and `val_select.py` now round every value once, from the exact value, which moves no printed cell; "
               f"{same_scripts}).", ""]
    if rounding:
        md += [f"{len(rounding)} of the {n_table} cells below differ in rounding only (reason \"rounded once\")"
               + (", each by one unit in the last printed digit" if one_unit else "") + ". `wr4_tables.py` and "
               "`val_select.py` now read every value from the run's `metrics.json` and round it once to the printed precision. On Nov 14 "
               "they read `runs.csv`, which keeps four significant digits, and rounded that value again, so a value that lies close to a "
               "rounding step could be printed on the other side of it. Written from four significant digits as on Nov 14, each of these "
               "cells is identical to its Nov 14 value.", ""]
    if n_table and n_table == len(rounding):
        md += ["No cell differs in the value itself: the circuits trained again give the same per-seed values to the printed precision "
               "(for the cells below, when written as on Nov 14), and apart from this rounding the scripts that write these tables "
               f"compute the same values as on Nov 14 ({same_scripts}).", ""]
    for name, ds in all_diffs.items():
        if not ds:
            continue
        md += [f"### `{name}`", "", "| table | row | column | Nov 14 | now | reason |", "|---|---|---|---|---|---|"]
        for h, lab, col, a, b in ds:
            own = owners(name, h, lab, col)
            if (name, h, lab, col) in rounding:
                reason = "rounded once, from the exact value" + (" (" + ", ".join(f"`{s}`" for s in own) + ")" if own else "")
            elif a in ("", "not run"):
                reason = "no value on Nov 14" + (f" ({', '.join(own)})" if own else "")
            elif own:
                reason = "the circuits trained again differ from those of Nov 14 (" + ", ".join(f"`{s}`" for s in own) + ")"
            else:
                reason = "written from the same runs as the cells of `wr4_tables.md` that differ"
            md.append(f"| {h} | {lab} | {col} | {a} | {b} | {reason} |")
        md.append("")
    md += ["## Figure values that differ", "",
           "`paper/fig_e3`: the plotted mean and error bar (sample standard deviation over the seeds) of the success panels. Counting rule: a seed "
           "with no valid encounter now counts as success 0 in the mean, as it always did in the tables; before, the figure left such a seed "
           "out. The fall panels and every other figure (`fig_e1`, `fig_selected`, `fig_warmstart`, `fig_e5`) plot per-seed values or rates "
           "that the rule does not touch; their plotted values change only if a table cell above changed. The figure files themselves are "
           "drawn again at every run and are not compared (`fig_e3` also has a new layout).", ""]
    if fig:
        md += ["| panel | series | noise std | mismatch | seeds | Nov 14 rule: mean ± sd | now: mean ± sd | reason |", "|---|---|---|---|---|---|---|---|"]
        md += [f"| {p} | {s} | {noise:g} | {m:g} | {n} | {a} | {b} | counting rule (a seed with no valid encounter counts as 0) |" for p, s, noise, m, a, b, n in fig]
    else:
        md += ["None: no plotted arm has a seed without a valid encounter, so the rule changes no point."]
    md.append("")
    md += ["## Every sweep of the pipeline against its Nov 14 values", "",
           "The run directories of Nov 14 were not kept, so every sweep that existed on Nov 14 was run again from its committed definition "
           "and seeds: trained where the sweep trains, evaluated only where it holds hand or digital designs or evaluates saved circuits. "
           f"{len(ADDED_AFTER)} sweeps were first run after Nov 14 and have no earlier value (" + ", ".join(f"`{s}`" for s in ADDED_AFTER) + "). "
           "\"Cells\" counts the cells of `wr4_tables.md`, `val_selection.md` and `paired_stats.md` that the sweep stands behind (per-seed "
           "values, their means and the intervals computed from them); the cells of `derisk.md` and of the LaTeX tables are compared above "
           "but not counted per sweep. A sweep reproduces when every one of its cells that had a value on Nov 14 is identical now or "
           "differs in rounding only (written as on Nov 14, it is identical; see \"Table cells that differ\"). A "
           "first-stage sweep has no cell of its own: its circuits are the starting point of the sweep named in its row.", "",
           "| sweep | cells | with a Nov 14 value | differ in rounding only | differ in value | result |", "|---|---|---|---|---|---|"]
    md += [f"| `{s}` | {status[s][0]} | {status[s][1]} | {status[s][3]} | {status[s][2]} | {verdict(s)} |" for s in pipeline]
    md.append("")
    OUT.write_text("\n".join(md) + "\n")
    print(f"wrote {OUT}: {total} cells and {n_fig} figure points compared, {n_changed} differ ({len(rounding)} table cells in rounding "
          f"only), {len(flips)} verdict changes, {len(bad)} sweeps do not reproduce, {len(structural)} structural notes")


if __name__ == "__main__":
    main()
