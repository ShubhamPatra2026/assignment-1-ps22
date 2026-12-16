# Assignment 1 (PS22): Extractive and Generative QA on NewsQA

| File | What it is |
|---|---|
| `Assignment1_PS22_Complete.ipynb` | **Part A.** The whole assignment in one notebook. Run and submit this |
| `assignment1_ps22_complete.py` | The same code as one script |
| `dev1_extractive_qa.py` to `dev4_generative_eval_synthesis.py` | **Part B.** One module per developer |
| `run_all.py` | Runs all four modules in order |
| `setup_env.py` | Automatic setup. Already included in the notebook |
| `newsqa_loader.py`, `psqa_common.py` | Shared code, used by everyone |
| `ANALYSIS.md` | Formulas, metric biases, and a guide for writing the analysis |
| `SCREENSHOTS.md` | What each person should capture for Part C |
| `tools/build_complete.py` | Rebuilds the notebook and script from the modules |

## 1. Run it on the Virtual Lab

1. Put `Assignment1_PS22_Complete.ipynb` and `combined-newsqa-data-v1.json` in one folder.
2. Open the notebook with the normal **Python 3** kernel and choose *Run All*.

That is all. The notebook needs no other file from this folder. Its setup cell:

- finds the dataset (also in Downloads, Desktop or Documents, and inside a .zip with "newsqa" in its name)
- installs the missing Python packages without touching the lab's PyTorch
- installs Ollama in your home folder, without admin rights and without the GPU libraries
- starts the Ollama server and downloads `llama3.1:8b`, RoBERTa and MiniLM

The first run needs internet access and downloads about 7 GB. Later runs skip what is already there.

**Quick trial first:** in the *Settings* cell set `SAMPLE_SIZE` to `"12"` and *Run All*. Then set it back to `"100"` and *Run All* again.

**Dataset:** do not use the MRQA version of NewsQA, because it has no unanswerable questions.

## 2. Run the developer modules (Part B)

```bash
python run_all.py --setup          # does the same setup, then runs all four modules
python run_all.py --self-test      # unit tests only, a few seconds
python run_all.py --check          # packages, dataset, Ollama, disk
python dev1_extractive_qa.py       # one developer's part (needs the setup done once)
```

If the server is not running when you start a single module, run `python setup_env.py` first.

**On a Windows laptop** everything works the same way, except that you install Ollama yourself from https://ollama.com/download.

**If a run is interrupted,** start it again. Every model answer is saved as soon as it is produced.

**Expected time.** Measured on a small 2-core machine with `llama3.2:3b`: Pipeline A 0.7 s per question, Pipeline B about 7 s, judges about 20 s. Your VM has more cores, but the 8B model is heavier. Use the 12-question trial to estimate.

## 3. Who owns what

| | Developer 1 | Developer 2 | Developer 3 | Developer 4 |
|---|---|---|---|---|
| Marks | Task 1, Pipeline A: 3 | Task 2 Part I: 2 | Task 1, Pipeline B: 3 | Task 2 Part II: 2 |
| Builds | Loader, RoBERTa windows, Top-10, no-answer flag | Recall@K, MRR, MAP, plots, Critical Analyses 1 and 2 | Chunking, retrieval, grounded prompt, LLM | Faithfulness, Answer Relevance, comparison, human study |
| Reads | `combined-newsqa-data-v1.json` | `pipeline_a_outputs.json` | `stratified_newsqa_eval.json` | Both `pipeline_*_outputs.json` |
| Writes | `pipeline_a_outputs.json` | `metrics_a.json`, 2 figures, `analysis_a.md` | `pipeline_b_outputs.json` | `metrics_b.json`, 1 figure, `analysis_b.md`, rating sheet |
| Needs | CPU only | Developer 1's file | Ollama | Files from 1 and 3, Ollama |

Each module runs alone with `python devN_*.py`, and only its tests with `--self-test`. Developers 1 and 3 can work at the same time. To work on separate VMs, share the `artifacts/` folder. Every file records which sample it came from, so mixing two different samples stops with a clear error.

**Output contract**

```text
pipeline_a_outputs.json  results[]: id, question, is_unanswerable, gold_answers,
    candidates[10]{rank, text, start, end, logit, confidence}, no_answer{flag, confidence, ...},
    final_answer, final_confidence
pipeline_b_outputs.json  results[]: id, question, is_unanswerable, gold_answers,
    retrieved[4]{chunk_id, text, start, end, score}, gold_retrieved, raw_response, answer,
    is_unanswerable_flag, flag_type, seconds
```

## 4. Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `SAMPLE_SIZE` | 100 | Evaluation questions: 75% answerable, 25% unanswerable |
| `CALIB_SIZE` | 80 | Train-split questions used to fit the no-answer threshold and temperature |
| `OLLAMA_MODEL`, `OLLAMA_FALLBACK_MODEL` | `llama3.1:8b`, `llama3.2:3b` | Generator |
| `JUDGE_MODEL` | same as generator | Use a different model to avoid self-judging bias |
| `RETRIEVAL_SCOPE` | `article` | `corpus` searches all loaded articles |
| `TORCH_THREADS` | up to 16 | Try 8 if it is faster: 16 vCPUs are usually 8 physical cores |

## 5. If something goes wrong

| Message | Fix |
|---|---|
| `Cannot reach Ollama` | Run the notebook's setup cell again, or `python setup_env.py` |
| `Model ... is not installed` | Run the setup cell again |
| `pip could not install` or `Could not download` | The lab has no internet access, or it blocks that site. Check the connection and run the cell again: downloads continue where they stopped |
| `combined-newsqa-data-v1.json was not found` | Put the file next to the notebook and run the cell again |
| Results go to `artifacts_linux` | `artifacts` came from another computer, so it was left alone |
| Keras or TensorFlow error on import | Restart the kernel and run from the first cell. The code switches TensorFlow off, but only before `transformers` is first imported |
| `... was produced from a different evaluation sample` | Re-run the module named in the message |
| You edited a `dev*.py` file | `python tools/build_complete.py` updates the notebook. Copy your written answers out first, because it rewrites the file |

## 6. Design choices you may be asked about

- **Two fixes to the loader in the brief.** It stripped the article before slicing, which would shift every answer in an article that starts with a blank. Its `start`/`end` also did not match the trimmed answer text.
- **Calibration uses separate questions.** Tuning the no-answer threshold on the 100 test questions would inflate the results.
- **Retrieval inside one article by default.** "Unanswerable" in NewsQA means "not in this article". Over a whole corpus, the label is no longer reliable. Retrieval scores are printed for both.
- **Boundary variants are merged.** "Obama" and "Barack Obama" count as one correct answer in Recall and MAP.
- **The judge is tested before it is trusted.** It first rates 11 invented cases with known answers, and the result is printed. These cases never enter the scores.
- **The judge is also audited on the real run.** Some answers must be supported (exact gold answer, gold span retrieved), and answers swapped in from other articles must not be. In our trial, `llama3.2:3b` wrongly rejected 6 of 26 supported answers and accepted 0 of 12 swapped ones, so its Faithfulness score was too low. Prefer the 8B model as judge, and check this line in your own run.
