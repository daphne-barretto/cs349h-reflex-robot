"""Every reported value that changed since the tables of Nov 14, 2026 -> docs/results/number_changes.md.

    python scripts/number_changes.py

The tables as they stood on Nov 14 are kept in docs/results/nov14/. This script compares them, cell by cell, with
the same files as they are now (docs/results/wr4_tables.md, val_selection.md, paired_stats.md, derisk.md and the
LaTeX tables under docs/results/paper/), and lists every cell that differs with its old value and its new value.

Three things changed between the two states:
  * the run directories of Nov 14 were not kept; every sweep was trained again from the committed sweep
    definitions and seeds (docs/results/manifest.md). A sweep reproduces when every per-seed value it contributes
    to these tables is identical to the printed precision;
  * the seed means of the E3 figure count a seed with no valid encounter as success 0 (they left such a seed out
    before); the tables always counted it as 0. The figure values are computed here under both rules;
  * nothing else: the scripts that write these tables are unchanged.

A cell that holds an interval "x (a to b)" changes verdict when 0 was outside the old interval and is inside the
new one, or the reverse; such cells are listed first. Sweeps that do not reproduce are listed first as well.
"""

import re
import sys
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
INTERVAL = re.compile(r"([+\-−]?\d+(?:\.\d+)?)\s*\(\s*([+\-−]?\d+(?:\.\d+)?)\s*(?:to|,)\s*([+\-−]?\d+(?:\.\d+)?)\s*\)")

# Which sweep stands behind which rows: (file, heading pattern, row-label pattern) -> sweeps. Only used to name the
# sweep when a per-seed value differs.
SWEEP_OF = [
    ("wr4_tables.md", r"T1 wall avoidance", r"", "phase3_ideal, phase3_core, phase3_ext"),
    ("wr4_tables.md", r"bits per parameter", r"", "ledge_E4_round, ledge_E4_train, ledge_E4_cont"),
    ("wr4_tables.md", r"E5 with a time-scale warm start", r"", "ledge_E5w2v, ledge_E5w3v, ledge_E5w4v"),
    ("wr4_tables.md", r"E5: controller time scale", r"sampled", "ledge_E5d1, ledge_E5d2"),
    ("wr4_tables.md", r"E5: controller time scale", r"", "ledge_E5a1, ledge_E5a2"),
    ("wr4_tables.md", r"noise cells", r"", "ledge_C, ledge_C2, ledge_C4, ledge_E6n2, ledge_E6nf2, ledge_E6nw (noise cells)"),
    ("wr4_tables.md", r"T2 ledge escape at 5", r"6 cells", "ledge_E2n6, ledge_E2n6b"),
    ("wr4_tables.md", r"mismatch cells at noise 0", r"trainable", "ledge_E6c1, ledge_E6c2"),
]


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


def compare_file(name):
    """[(heading, row label, column, old, new)] plus structural notes (rows or tables present on one side only)."""
    parse = tex_tables if name.endswith(".tex") else md_tables
    old_t, new_t = parse((OLD / name).read_text()), parse((NEW / name).read_text())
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
                notes.append(f"\"{key[0]}\": row \"{label}\" is only in the {'new' if rk in kn else 'Nov 14'} file")
                continue
            for i in range(max(len(ko[rk]), len(kn[rk]))):
                if i in lab:
                    continue
                a = ko[rk][i] if i < len(ko[rk]) else ""
                b = kn[rk][i] if i < len(kn[rk]) else ""
                n_cells += 1
                if a != b:
                    col = (hn[i] if i < len(hn) else ho[i] if i < len(ho) else f"column {i + 1}")
                    diffs.append((key[0], label, col, a, b))
    return diffs, notes, n_cells


def sweeps_behind(name, heading, label):
    for f, hp, lp, sweeps in SWEEP_OF:
        if f == name and re.search(hp, heading) and re.search(lp, label):
            return sweeps
    return "see docs/results/manifest.md"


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
    per_seed = [(name,) + d for name, ds in all_diffs.items() for d in ds if "per seed" in d[2].lower() or name.endswith(".tex")]
    bad_sweeps = sorted({sweeps_behind(n, h, lab) for n, h, lab, *_ in per_seed})
    structural = [f"{name}: {n}" for name, ns in all_notes.items() for n in ns]

    md = ["# Values that changed since the tables of Nov 14, 2026", "",
          "Generated by `scripts/number_changes.py` (docstring: what is compared and why values can differ). The Nov 14 tables are kept in "
          "`docs/results/nov14/`; the current ones are `wr4_tables.md`, `val_selection.md`, `paired_stats.md`, `derisk.md` and the LaTeX "
          "tables in `paper/`.", "",
          "## At a glance", "",
          f"* Cells compared: **{total}** table cells in {len(MD_FILES) + len(TEX_FILES)} files and **{n_fig}** points of the E3 figure.",
          f"* Values that differ: **{n_changed}** ({n_changed - len(fig)} table cells, {len(fig)} figure points).",
          f"* Verdict changes (an interval that excluded 0 now includes it, or the reverse): **{len(flips)}**" + (":" if flips else "."),
          ]
    md += [f"  * `{n}`, {h}, {lab}, {col}: {a} → {b}" for n, h, lab, col, a, b in flips]
    md += [f"* Sweeps that do not reproduce their Nov 14 per-seed values: **{len(bad_sweeps) if per_seed else 0}**" + (":" if per_seed else ".")]
    md += [f"  * {s}" for s in bad_sweeps] if per_seed else []
    md += [f"* Rows or tables present in one state only: **{len(structural)}**" + (":" if structural else ".")]
    md += [f"  * {s}" for s in structural]
    md.append("")
    md += ["## Table cells that differ", ""]
    if n_changed - len(fig) == 0:
        md += ["None. Every cell of every compared table is identical to its Nov 14 value: the regenerated circuits give the same "
               "per-seed values to the printed precision, and the table scripts are unchanged.", ""]
    for name, ds in all_diffs.items():
        if not ds:
            continue
        md += [f"### `{name}`", "", "| table | row | column | Nov 14 | now | reason |", "|---|---|---|---|---|---|"]
        for h, lab, col, a, b in ds:
            reason = (f"regenerated circuit differs from the Nov 14 one ({sweeps_behind(name, h, lab)})"
                      if ("per seed" in col.lower() or name.endswith(".tex")) else "follows from a per-seed value that differs")
            md.append(f"| {h} | {lab} | {col} | {a} | {b} | {reason} |")
        md.append("")
    md += ["## Figure values that differ", "",
           "`paper/fig_e3`: the plotted mean and error bar (standard deviation over the seeds) of the success panels. Counting rule: a seed "
           "with no valid encounter now counts as success 0 in the mean, as it always did in the tables; before, the figure left such a seed "
           "out. The fall panels and every other figure (`fig_e1`, `fig_selected`, `fig_warmstart`, `fig_e5`) plot per-seed values or rates "
           "that the rule does not touch; they change only if a table cell above changed.", ""]
    if fig:
        md += ["| panel | series | noise std | mismatch | seeds | Nov 14 rule: mean ± sd | now: mean ± sd | reason |", "|---|---|---|---|---|---|---|---|"]
        md += [f"| {p} | {s} | {noise:g} | {m:g} | {n} | {a} | {b} | counting rule (a seed with no valid encounter counts as 0) |" for p, s, noise, m, a, b, n in fig]
    else:
        md += ["None: no plotted arm has a seed without a valid encounter, so the rule changes no point."]
    md.append("")
    OUT.write_text("\n".join(md) + "\n")
    print(f"wrote {OUT}: {total} cells and {n_fig} figure points compared, {n_changed} differ, {len(flips)} verdict changes, {len(structural)} structural notes")


if __name__ == "__main__":
    main()
