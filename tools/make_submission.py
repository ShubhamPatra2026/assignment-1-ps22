#!/usr/bin/env python3
"""
Checks whether the assignment is ready and builds the submission zip:
    python tools/make_submission.py            checks, then writes PS22_submission.zip
    python tools/make_submission.py --check    checks only

Only the files listed below go in. The NewsQA dataset, the samples that contain full CNN articles, the cache files,
the backup folder and the review workbook always stay out. ANALYSIS.md stays out while it still has [WRITE] marks.
(uses only the standard library)
"""
import json
import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = "Assignment1_PS22_Complete.ipynb"
FILES = [NOTEBOOK, "assignment1_ps22_complete.py", "dev1_extractive_qa.py", "dev2_extractive_eval_analysis.py", "dev3_rag_qa_ollama.py",
         "dev4_generative_eval_synthesis.py", "demo_ask.py", "newsqa_loader.py", "psqa_common.py", "run_all.py", "setup_env.py",
         "requirements.txt", "README.md"]
RESULTS = ["*.png", "analysis_*.md", "metrics_*.json", "pipeline_*_outputs.json", "human_ratings/*.csv"]
IMAGES = {".png", ".jpg", ".jpeg"}


def artifacts_dir() -> Path:
    """The folder with the newest results ('artifacts', or 'artifacts_linux' if the setup chose that)."""
    named = os.environ.get("ARTIFACTS_DIR")
    found = [Path(named)] if named else [p for p in ROOT.glob("artifacts*") if (p / "pipeline_a_outputs.json").exists()]
    return max(found, key=lambda p: (p / "pipeline_a_outputs.json").stat().st_mtime if p.exists() else 0, default=ROOT / "artifacts")


def source(c: dict) -> str:
    return "".join(c["source"])


def check_notebook() -> list:
    cells = json.loads((ROOT / NOTEBOOK).read_text(encoding="utf-8"))["cells"]
    code = [c for c in cells if c["cell_type"] == "code" and source(c).strip()]
    text = "\n".join(source(c) for c in cells if c["cell_type"] == "markdown")
    printed = "\n".join("".join(o.get("text", [])) for c in code for o in c["outputs"])
    not_run = sum(c["execution_count"] is None for c in code)
    failed = sum(any(o["output_type"] == "error" for o in c["outputs"]) for c in code)
    team = re.findall(r"^\|(.*?)\|(.*?)\| *Developer \d", text, flags=re.M)
    blank = re.findall(r"^- \*\*.*:\*\*[ \t]*$", text, flags=re.M)
    return [("G02  no Google Colab cell", not any("google.colab" in source(c) for c in code), "delete the cell that mentions google.colab"),
            ("G01  every code cell was run", not_run == 0, f"{not_run} of {len(code)} code cells have not been run"),
            ("G01  no cell ended in an error", failed == 0, f"{failed} cells show an error"),
            ("G01  it ran on the Virtual Lab", "Rocky Linux" in printed, "the 'Virtual Lab evidence' output does not mention Rocky Linux"),
            ("G16  names and BITS IDs", bool(team) and all(n.strip() and i.strip() for n, i in team), "fill in the table in the first cell"),
            ("G08  your own interpretation", not blank, f"{len(blank)} points in the two 'Our ...' cells are empty")]


def check_files(arts: Path) -> list:
    b = arts / "analysis_b.md"
    shots = [p for p in (ROOT / "screenshots").glob("*") if p.suffix.lower() in IMAGES] if (ROOT / "screenshots").exists() else []
    return [("G07  human ratings", b.exists() and "NOT DONE YET" not in b.read_text(encoding="utf-8"), "rate the sheet, then run the last code cell again"),
            ("G03  screenshots", bool(shots), "save them in a folder called 'screenshots'")]


def collect(arts: Path) -> list:
    """[(file, name in the zip)]"""
    out = [(ROOT / f, f) for f in FILES if (ROOT / f).exists()]
    analysis = ROOT / "ANALYSIS.md"
    if analysis.exists() and "**[WRITE]**" not in re.sub(r"^How to use this file.*$", "", analysis.read_text(encoding="utf-8"), flags=re.M):
        out.append((analysis, "ANALYSIS.md"))
    out += [(p, f"artifacts/{p.relative_to(arts).as_posix()}") for pattern in RESULTS for p in sorted(arts.glob(pattern))]
    if (ROOT / "screenshots").exists():
        out += [(p, f"screenshots/{p.name}") for p in sorted((ROOT / "screenshots").iterdir()) if p.suffix.lower() in IMAGES]
    return out


def main() -> None:
    arts = artifacts_dir()
    checks = check_notebook() + check_files(arts)
    for name, ok, hint in checks:
        print(f"  {'ok  ' if ok else 'TODO'} {name}" + ("" if ok else f"  ->  {hint}"))
    todo = sum(not ok for _, ok, _ in checks)
    print("\nEverything is ready." if not todo else f"\n{todo} points are still open.")
    if "--check" in sys.argv:
        raise SystemExit(1 if todo else 0)
    files, target = collect(arts), ROOT / "PS22_submission.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for path, name in files:
            z.write(path, name)
    print(f"Wrote {target.name}: {len(files)} files, {target.stat().st_size / 1e6:.1f} MB. The dataset, cache files and article samples are not in it.")
    if "ANALYSIS.md" not in {name for _, name in files}:
        print("ANALYSIS.md was left out because it still has [WRITE] marks. Its theory is already in the notebook.")
    if todo:
        print("This is a TRIAL zip. Finish the open points above before you submit.")


if __name__ == "__main__":
    main()
