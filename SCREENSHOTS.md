# Virtual Lab verification and screenshots (Part C)

Every screenshot should show the **Virtual Lab window** (its desktop or browser frame) and the date. Run this first in the terminal you will capture:

```bash
whoami; hostname; date; grep PRETTY_NAME /etc/os-release; lscpu | grep "Model name"
```

## Everyone

| # | Command or cell | Must be visible |
|---|---|---|
| 0a | The command above, or the *Virtual Lab evidence* notebook cell | Username, host, Rocky Linux, Xeon CPU |
| 0b | `python run_all.py --self-test` | `All self-tests passed.` |
| 0c | The notebook's `[setup]` output, or `python run_all.py --check` | Model names and `READY`, or all lines `ok` |

## Developer 1: `python dev1_extractive_qa.py`

| # | Capture |
|---|---|
| 1a | Dataset summary: 375 answerable, 125 unanswerable, filtered `badQuestion` count |
| 1b | `[calibration]` line with tau and temperature |
| 1c | TEST CASE *answered correctly*: question, ground truth, all 10 ranked candidates with confidence |
| 1d | TEST CASE *correctly flagged*: `no_answer flag=True` |
| 1e | One failure case. Showing failures is evidence of honest evaluation |

## Developer 2: `python dev2_extractive_eval_analysis.py`

| # | Capture |
|---|---|
| 2a | Unit tests with hand-computed values |
| 2b | Table with Recall@K, MRR and MAP in five settings |
| 2c | `artifacts/fig_recall_at_k.png`, the mandatory plot |
| 2d | `artifacts/fig_diagnostics_a.png` |
| 2e | Near-miss table from Critical Analysis 2 |

## Developer 3: `python dev3_rag_qa_ollama.py`

| # | Capture |
|---|---|
| 3a | `~/.local/share/ps22/ollama/bin/ollama ps` while it runs, proving the model is local (just `ollama ps` if Ollama was already installed) |
| 3b | Retrieval check, article and corpus |
| 3c | TEST CASE *answered*: question, full retrieved passages, ground truth, generated response. Take two screenshots if it does not fit |
| 3d | TEST CASE *flagged "Unanswerable"* |
| 3e | Table UNANSWERABLE FLAG vs GROUND TRUTH, with the line for the LLM alone |
| 3f | Optional: the demo cell, or `python demo_ask.py "your question" --article 0` |

## Developer 4: `python dev4_generative_eval_synthesis.py`

| # | Capture |
|---|---|
| 4a | Judge check on 11 cases |
| 4b | FINAL SCORES: Faithfulness, Answer Relevance and the A/B table |
| 4c | One JUDGE LOG with claims, evidence and verdicts |
| 4d | `artifacts/fig_comparison.png` |
| 4e | Human correlation table, after the rating sheets are filled in |

## Before submitting

Save the screenshots in a folder called `screenshots` next to the notebook. Then run `python tools/make_submission.py`: it checks most of this list and builds the zip.

- [ ] Names and BITS IDs are in the first notebook cell
- [ ] The notebook was run top to bottom on the Virtual Lab with the real NewsQA file, and the outputs are saved in it
- [ ] The *Our interpretation* and *Our conclusions* cells are written in your own words
- [ ] Human ratings are in, and `analysis_b.md` no longer says **NOT DONE YET**
- [ ] The report names the models actually used, including a fallback
- [ ] `combined-newsqa-data-v1.json` is **not** in the submission: it is large and has its own licence

**Working only in the notebook?** Every item above except 3a also appears as output in the notebook, under the RUN cell of the same developer.
