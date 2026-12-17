# Assignment 1 (PS22): Extractive and Generative QA on NewsQA

| File | What it is |
|---|---|
| `Assignment1_PS22_Complete.ipynb` | The whole assignment in one notebook. Run and submit this. Sections 1 to 3 are the PDF's **Part A** (extractive pipeline), sections 4 and 5 its **Part B** (generative pipeline) |
| `assignment1_ps22_complete.py` | The same code as one script |
| `dev1_extractive_qa.py` to `dev4_generative_eval_synthesis.py` | The same work as one module per developer. `dev1` and `dev2` are Part A, `dev3` and `dev4` are Part B |
| `demo_ask.py` | Type a question and see both pipelines answer |
| `run_all.py` | Runs all four modules in order |
| `setup_env.py` | Automatic setup. Already included in the notebook |
| `newsqa_loader.py`, `psqa_common.py` | Shared code, used by everyone |
| `ANALYSIS.md` | Formulas, metric biases, and a guide for writing the analysis |
| `SCREENSHOTS.md` | What each person should capture for Part C |
| `tools/build_complete.py` | Rebuilds the notebook and script from the modules |
| `tools/make_submission.py` | Checks what is still missing and builds the submission zip without the dataset |

## 1. Run it on the Virtual Lab

1. Put `Assignment1_PS22_Complete.ipynb` and `combined-newsqa-data-v1.json` in one folder.
2. Open the notebook with the normal **Python 3** kernel and choose *Run All*.

That is all. The notebook needs no other file from this folder. Its setup cell:

- finds the dataset (also in Downloads, Desktop or Documents, and inside a .zip with "newsqa" in its name)
- installs the missing Python packages without touching the lab's PyTorch
- installs Ollama in your home folder, without admin rights and without the GPU libraries
- starts the Ollama server and downloads `llama3.1:8b`, RoBERTa and MiniLM

The first run needs internet access and downloads about 7 GB. Later runs skip what is already there.

**Quick trial first:** in the *Settings* cell set `SAMPLE_SIZE` to `"40"`, `SAMPLE_SIZE_B` to `"12"` and `CALIB_SIZE` to `"40"`, and *Run All*. Then set them back to `"500"`, `"100"` and `"400"` and *Run All* again. The numbers of the trial mean nothing; it only shows that everything works.

**Dataset:** do not use the MRQA version of NewsQA, because it has no unanswerable questions.

## 2. Run the developer modules

```bash
python run_all.py --setup          # does the same setup, then runs all four modules
python run_all.py --self-test      # unit tests only, a few seconds
python run_all.py --check          # packages, dataset, Ollama, disk
python dev1_extractive_qa.py       # one developer's part (needs the setup done once)
python demo_ask.py "Who was arrested?" --article 3
python tools/make_submission.py    # what is still missing, then the submission zip
```

If the server is not running when you start a single module, run `python setup_env.py` first.

**On a Windows laptop** everything works the same way, except that you install Ollama yourself from https://ollama.com/download.

**If a run is interrupted,** start it again. Every model answer is saved as soon as it is produced.

**Expected time.** Measured on a small 2-core machine: Pipeline A about 1 second per question, Pipeline B 9 seconds with `llama3.2:3b` and 21 seconds with `llama3.1:8b`, the judges about 20 and 80 seconds per answer. Your VM has more cores. Use the quick trial to estimate.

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
    is_unanswerable_flag, flag_type, p_not_stated, flag_without_check, seconds
```

## 4. Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `SAMPLE_SIZE` | 500 | Questions for Pipeline A: 75% answerable, 25% unanswerable |
| `SAMPLE_SIZE_B` | 100 | Questions for Pipeline B and its judges. Always a part of Pipeline A's questions, so the comparison is fair |
| `CALIB_SIZE` | 400 | Train-split questions used to fit Pipeline A's no-answer threshold and temperature |
| `CHECK_TAU` | per model | Pipeline B answers `Unanswerable` if its second check gives more than this probability that the answer is not stated. 0.1 for `llama3.1:8b`, 0.5 for other models; `1` switches the check off |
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

- **Loader detail.** Articles are not trimmed before slicing, so the answer offsets always fit. This has no effect on our file (none of its 12,744 articles starts with a blank), so do not present it as an improvement.
- **Calibration uses separate questions.** Tuning the no-answer thresholds on the test questions would inflate the results.
- **Retrieval inside one article by default.** "Unanswerable" in NewsQA means "not in this article". Over a whole corpus that label is no longer reliable, because another article may hold the answer. The price of the harder setting, measured in our trial: the top 4 passages contain the answer for 87% of questions within the article and for 56% across all 96 loaded articles. Your run prints both numbers.
- **Only confirmed answers count as correct.** At least two people must agree on a span. Raw crowd answers include fragments such as "He". The results table shows both versions and explains the difference.
- **A second check for unanswerable questions.** Small LLMs rarely refuse by themselves. A second request asks only whether the passages state the answer and reads the probability of "No". In our trial with `llama3.1:8b` it raised the unanswerable questions caught from 4 to 8 of 25, and the answerable ones wrongly refused from 4 to 7 of 75. With `llama3.2:3b` it caught 6 instead of 2 but wrongly refused 13 instead of 2, so use the 8B model. These are small counts: present it as a trade-off, not as a solved problem.
- **A larger reader was tested and not used.** On 160 to 200 train questions, `deberta-v3-base-squad2` and `roberta-large-squad2` were no better at spotting unanswerable questions than `roberta-base-squad2` (AUC 0.69 and 0.67 against 0.74) and 2 to 4 times slower.
- **Boundary variants are merged.** "Obama" and "Barack Obama" count as one correct answer in Recall and MAP.
- **The judge is tested before it is trusted.** It first rates 11 invented cases with known answers, and the result is printed. These cases never enter the scores.
- **The judge is also audited on the real run.** Some answers must be supported (exact gold answer, gold span retrieved), and answers swapped in from other articles must not be. In our trials `llama3.2:3b` wrongly rejected 5 of 32 supported answers and `llama3.1:8b` 2 of 24, but the 8B model accepted at least part of 3 of 12 swapped answers, and the 3B model none of 12. No judge is free of errors, so report the "Judge audit" line of your own run next to the Faithfulness score.
