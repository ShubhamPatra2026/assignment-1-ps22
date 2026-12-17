#!/usr/bin/env python3
"""
Builds the complete notebook and script from the developer modules, so they can never drift apart:
    Assignment1_PS22_Complete.ipynb   the notebook to run and submit
    assignment1_ps22_complete.py      the same code as one script

Run it again after editing any dev*.py file:   python tools/build_complete.py
(uses only the standard library)
"""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULES = ["newsqa_loader", "psqa_common", "dev1_extractive_qa", "dev2_extractive_eval_analysis", "dev3_rag_qa_ollama",
           "dev4_generative_eval_synthesis", "demo_ask"]


def code_cells(module: str) -> list:
    """Split at '# %%' markers; '[module-only]' cells (sibling imports, command line) are left out."""
    text = (ROOT / f"{module}.py").read_text(encoding="utf-8")
    parts = re.split(r"^# %% (.*)$", text, flags=re.M)[1:]
    return [(title.strip(), body.strip("\n")) for title, body in zip(parts[::2], parts[1::2]) if "[module-only]" not in title]


def theory(name: str) -> str:
    text = (ROOT / "ANALYSIS.md").read_text(encoding="utf-8")
    return re.search(rf"<!-- cell:{name} -->\n(.*?)<!-- /cell -->", text, flags=re.S).group(1).strip()


INTRO = """# Assignment 1 (PS22): Building and Evaluating Question Answering Systems

**Pipeline A:** extractive QA with RoBERTa, Top-10 ranked spans and a no-answer flag
**Pipeline B:** retrieval-augmented generation with a local LLM in Ollama
**Focus:** rank-aware metrics from scratch, LLM-as-a-Judge, and what each metric fails to see

| Name | BITS ID | Part |
|---|---|---|
| | | Developer 1: data and Pipeline A |
| | | Developer 2: Recall@K, MRR, MAP and analysis |
| | | Developer 3: Pipeline B |
| | | Developer 4: judges and synthesis |

**To run:** put `combined-newsqa-data-v1.json` next to this notebook and choose *Run All*. The notebook installs what is missing (Python packages, Ollama, the models), starts the LLM server and runs everything. Finished work is saved, so after an interruption *Run All* continues where it stopped."""

SETTINGS = '''# Settings for this run. Change a value here, then Run All.
# Quick trial: SAMPLE_SIZE 40, SAMPLE_SIZE_B 12, CALIB_SIZE 40.
import os
SETTINGS = {
    "SAMPLE_SIZE": "500",             # Pipeline A (about 1 second each): 75% answerable, 25% unanswerable
    "SAMPLE_SIZE_B": "100",           # Pipeline B and its judges: a part of the same questions, because the LLM is slow
    "CALIB_SIZE": "400",              # separate train questions used only to tune Pipeline A's no-answer threshold
    "OLLAMA_MODEL": "llama3.1:8b",    # or llama3.2:3b (faster, weaker)
    "JUDGE_MODEL": "",                # "" = the same model; a different one avoids self-judging bias
}
FROM_NOTEBOOK = globals().get("FROM_NOTEBOOK", set())       # values already set outside the notebook win
for name, value in SETTINGS.items():
    if name not in os.environ or name in FROM_NOTEBOOK:
        os.environ[name] = value
        FROM_NOTEBOOK.add(name)'''

VDI = '''# Evidence that this ran on the BITS CSIS Virtual Lab (screenshot this cell)
import getpass, platform, socket, time
print("user     :", getpass.getuser(), "| host:", socket.gethostname(), "|", time.strftime("%Y-%m-%d %H:%M:%S"))
print("system   :", platform.platform(), "| python", platform.python_version())
try:
    print("os       :", next(l.split("=")[1].strip().strip('"') for l in open("/etc/os-release") if l.startswith("PRETTY_NAME")))
    print("cpu      :", next(l.split(":")[1].strip() for l in open("/proc/cpuinfo") if "model name" in l), "x", os.cpu_count())
except (OSError, StopIteration):
    pass'''


def build() -> None:
    cells = [("md", INTRO), ("code", "Settings", SETTINGS), ("code", "Virtual Lab evidence", VDI)]
    add_md = lambda t: cells.append(("md", t))  # noqa: E731
    add_md("# 0. Automatic setup\nThe first run downloads about 7 GB in total. Later runs only check that everything is there.")
    cells.extend(("code", t, b) for t, b in code_cells("setup_env"))
    cells.append(("code", "RUN: setup", "setup_everything()"))

    def add_code(module: str) -> None:
        cells.extend(("code", t, b) for t, b in code_cells(module))

    add_md("# 1. Shared foundations\nDataset loader, configuration, text matching, checkpoints and the Ollama client.")
    add_code("newsqa_loader")
    add_code("psqa_common")
    add_md("# 2. Part A, Pipeline A: extractive QA (Developer 1)\nLong articles are read in overlapping windows (384 tokens, stride 128). Every valid start/end pair is scored, "
           "duplicates are merged, and \"no answer\" competes with the spans for probability. The no-answer threshold and the temperature are fitted on separate train-split questions.")
    add_code("dev1_extractive_qa")
    cells.append(("code", "RUN: Pipeline A", "self_test_dev1()\ncfg = Config()\npipeline_a = run_dev1(cfg)"))
    add_md("# 3. Part A, evaluating Pipeline A (Developer 2)\n\n" + theory("theory_a"))
    add_code("dev2_extractive_eval_analysis")
    cells.append(("code", "RUN: Recall@K, MRR, MAP, plots, Critical Analyses 1 and 2", "self_test_dev2()\nmetrics_a = run_dev2(cfg)"))
    add_md("### Our interpretation of Pipeline A\n*Write this in your own words, using the tables and plots above (see ANALYSIS.md for a guide).*\n\n"
           "- **Useful K and why:**\n- **Two near-miss cases, explained from the article:**\n- **What the confidence values tell a user:**")
    add_md("# 4. Part B, Pipeline B: generative QA with retrieval (Developer 3)\nArticle → sentence-aware overlapping chunks → MiniLM embeddings → cosine Top-4 → grounded prompt → local LLM → answer or `Unanswerable` → second check.\n\n"
           "Small LLMs rarely refuse by themselves. A second request therefore asks only whether the passages state the answer, and reads the probability of \"No\". "
           "Above a limit, fitted per model on train-split questions, the answer is replaced by `Unanswerable`.")
    add_code("dev3_rag_qa_ollama")
    cells.append(("code", "RUN: Pipeline B", "self_test_dev3()\npipeline_b = run_dev3(cfg)"))
    add_md("# 5. Part B, evaluating Pipeline B and comparing the pipelines (Developer 4)\n\n" + theory("theory_b"))
    add_code("dev4_generative_eval_synthesis")
    cells.append(("code", "RUN: Faithfulness, Answer Relevance, comparison", "self_test_dev4()\nmetrics_b = run_dev4(cfg)"))
    add_md("# 6. Demo: ask both pipelines your own question (Developers 1 and 3)\nChange the question or the article number and run the cell again. The second example asks for something the article cannot contain.")
    add_code("demo_ask")
    cells.append(("code", "RUN: demo", 'list_articles(cfg)\nask(cfg, "What is this story about?", article=0)\nask(cfg, "What is the population of the planet Mars?", article=0);'))
    add_md("### Our conclusions\n*Write this in your own words.*\n\n- **Which pipeline we would deploy, and for what:**\n- **Which metric misled us most, with an example:**\n- **Agreement with our human ratings:**")

    # Safety: one namespace, so a function defined twice would silently replace the first.
    script = []
    for c in cells:
        script.append("# %% [markdown]\n" + "\n".join("# " + l if l else "#" for l in c[1].splitlines()) if c[0] == "md" else f"# %% {c[1]}\n{c[2]}")
    source = "#!/usr/bin/env python3\n# Generated by tools/build_complete.py from the developer modules. Edit those, then rebuild.\n" + "\n\n".join(script) + "\n"
    names = [n.name for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise SystemExit(f"Defined twice across modules: {dupes}")
    (ROOT / "assignment1_ps22_complete.py").write_text(source, encoding="utf-8")

    nb_cells = []
    for i, c in enumerate(cells):
        text = c[1] if c[0] == "md" else f"# {c[1]}\n{c[2]}"
        base = {"cell_type": "markdown" if c[0] == "md" else "code", "id": f"cell{i:03d}", "metadata": {}, "source": text.splitlines(keepends=True)}
        nb_cells.append(base if c[0] == "md" else {**base, "execution_count": None, "outputs": []})
    nb = {"cells": nb_cells, "nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}}
    (ROOT / "Assignment1_PS22_Complete.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Built notebook ({len(cells)} cells) and script ({len(source.splitlines())} lines).")


if __name__ == "__main__":
    build()
