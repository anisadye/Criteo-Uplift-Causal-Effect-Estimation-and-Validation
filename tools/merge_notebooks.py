"""Merge the section notebooks into the single submitted notebook (owner: D, run by A).

    python tools/merge_notebooks.py --check          # lint only, writes nothing
    python tools/merge_notebooks.py                  # merge -> notebooks/00_final_report.ipynb
    python tools/merge_notebooks.py --execute        # merge, then Restart-and-Run-All in a fresh kernel

Rules (from the team plan, section 5):
  * The final notebook = skeleton title + ONE shared setup cell + sections 01..04 in order.
  * The shared setup cell is the first cell tagged `setup` in the skeleton. Every cell tagged
    `setup` inside a section notebook is dropped (it is a verbatim copy of the shared cell).
    Untagged cells are always kept, so section-specific imports are never lost.
  * Cells tagged `skip-merge` (scratch work) are dropped.
  * Before each section, the skeleton's section header is inserted.
  * Nothing in the section notebooks is modified. Problems are reported to the section owner
    (fix in the section, not in the merged notebook).

The lint (--check, also run before every merge) flags things that break Restart-and-Run-All on
another laptop: absolute paths, Colab-only calls, %pip / !pip installs, and names defined only
in a dropped setup cell but used later.
"""
from __future__ import annotations

import argparse
import copy
import re
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
SKELETON = NB / "00_final_report_skeleton.ipynb"
OUT = NB / "00_final_report.ipynb"
SECTIONS = [  # (file, owner, header shown in the merged notebook)
    ("dev/01_data_eda_design.ipynb", "A", "1. Question, data and scenario design (S1, S2, S3)"),
    ("dev/02_randomization_classical.ipynb", "B",
     "2. Randomization checks, identification, classical estimators and their validation"),
    ("dev/03_heterogeneous_policy.ipynb", "C", "3. ML estimators, heterogeneity, policy value and validation"),
    ("dev/04_validation_comparison.ipynb", "D", "4. Sensitivity, CI study, comparison and go-to methods"),
]

LINT = [
    (re.compile(r"[\"'](/Users/|/home/|[A-Za-z]:\\\\)"), "absolute path (breaks on other laptops)"),
    (re.compile(r"google\.colab|drive\.mount"), "Colab-only call (guard it with try/except ImportError)"),
    (re.compile(r"^\s*[%!]\s*pip\s+install", re.M), "package install inside the notebook (use requirements.txt)"),
]
DEF_RE = re.compile(r"^\s*(?:import\s+[\w.]+\s+as\s+(\w+)|from\s+[\w.]+\s+import\s+(.+)|def\s+(\w+)|(\w+)\s*=)",
                    re.M)


def tags(cell):
    return set(cell.get("metadata", {}).get("tags", []))


def names_defined(src: str) -> set:
    out = set()
    for m in DEF_RE.finditer(src):
        alias, frm, fn, var = m.groups()
        if alias:
            out.add(alias)
        if fn:
            out.add(fn)
        if var:
            out.add(var)
        if frm:
            for part in frm.replace("(", "").replace(")", "").split(","):
                part = part.strip()
                if part:
                    out.add(part.split(" as ")[-1].strip())
    return {n for n in out if n and n != "*"}


def lint(path: Path, owner: str, shared_names: set) -> list[str]:
    nb = nbformat.read(path, as_version=4)
    issues = []
    dropped_names = set()
    for i, c in enumerate(nb.cells):
        if c.cell_type != "code" or "skip-merge" in tags(c):   # dropped by the merge: not linted
            continue
        if "setup" in tags(c):
            dropped_names |= names_defined(c.source)
            continue
        for rx, msg in LINT:
            if rx.search(c.source):
                issues.append(f"[{owner}] {path.name} cell {i}: {msg}")
    later = "\n".join(c.source for c in nb.cells if c.cell_type == "code" and "setup" not in tags(c))
    for name in sorted(dropped_names - shared_names):
        if re.search(rf"\b{re.escape(name)}\b", later):
            issues.append(f"[{owner}] {path.name}: '{name}' is defined only in this notebook's setup "
                          f"cell (dropped by the merge) but used later; move it to an untagged cell "
                          f"or into the shared setup cell")
    return issues


def merge(check_only=False, execute=False, clear_outputs=True, timeout=1800) -> int:
    sk = nbformat.read(SKELETON, as_version=4)
    setup = next((c for c in sk.cells if "setup" in tags(c)), None)
    if setup is None:
        sys.exit("skeleton has no cell tagged 'setup'")
    shared_names = names_defined(setup.source)
    issues, present = [], []
    for rel, owner, _ in SECTIONS:
        p = NB / rel
        if not p.exists():
            issues.append(f"[{owner}] {rel}: MISSING (section will be a placeholder)")
            continue
        present.append(rel)
        issues += lint(p, owner, shared_names)
    print("\n".join(issues) if issues else "lint: no issues")
    if check_only:
        return len(issues)

    out = nbformat.v4.new_notebook(metadata=copy.deepcopy(sk.metadata))
    intro = [c for c in sk.cells[: sk.cells.index(setup)] if c.cell_type == "markdown"]
    out.cells += [copy.deepcopy(c) for c in intro]
    out.cells.append(nbformat.v4.new_markdown_cell("## 0. Setup, config and data loading"))
    out.cells.append(copy.deepcopy(setup))
    for rel, owner, header in SECTIONS:
        out.cells.append(nbformat.v4.new_markdown_cell(f"# {header}\n*Section owner: {owner}. "
                                                       f"Source: `notebooks/{rel}`.*"))
        p = NB / rel
        if not p.exists():
            out.cells.append(nbformat.v4.new_markdown_cell(f"> Section missing at merge time ({rel})."))
            continue
        for c in nbformat.read(p, as_version=4).cells:
            if tags(c) & {"setup", "skip-merge"}:
                continue
            c = copy.deepcopy(c)
            if clear_outputs and c.cell_type == "code":
                c.outputs, c.execution_count = [], None
            out.cells.append(c)
    nbformat.validate(out)
    nbformat.write(out, OUT)
    print(f"merged {len(present)}/{len(SECTIONS)} sections -> {OUT.relative_to(ROOT)} ({len(out.cells)} cells)")
    if execute:
        from nbconvert.preprocessors import ExecutePreprocessor
        ep = ExecutePreprocessor(timeout=timeout, kernel_name="python3")
        ep.preprocess(out, {"metadata": {"path": str(ROOT)}})
        nbformat.write(out, OUT)
        print("executed top to bottom without errors")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="lint only")
    ap.add_argument("--execute", action="store_true", help="run the merged notebook in a fresh kernel")
    ap.add_argument("--keep-outputs", action="store_true", help="keep section outputs (default: clear)")
    a = ap.parse_args()
    merge(a.check, a.execute, not a.keep_outputs)
