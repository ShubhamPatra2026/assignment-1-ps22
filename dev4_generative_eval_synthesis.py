#!/usr/bin/env python3
"""
DEVELOPER 4 - Pipeline B evaluation (LLM-as-a-Judge) and cross-pipeline synthesis  [Task 2 Part II, 2 marks]

IN   artifacts/pipeline_a_outputs.json, artifacts/pipeline_b_outputs.json, artifacts/stratified_newsqa_eval.json
OUT  artifacts/metrics_b.json                  judge scores per answer and all summary numbers
     artifacts/fig_comparison.png              Pipeline A vs B, and outcome breakdown of B
     artifacts/analysis_b.md                   cross-pipeline critical analysis with measured values
     artifacts/human_ratings/TEMPLATE.csv      blind rating sheet for YOUR team to fill in

Run:  python dev4_generative_eval_synthesis.py            (self-test, then evaluation)
      python dev4_generative_eval_synthesis.py --self-test

Human judgement: copy TEMPLATE.csv to artifacts/human_ratings/<your_name>.csv, rate the rows 1-5, then run
this module again. It computes agreement between raters and the correlation of every metric with your ratings.
Nothing is ever invented: without rating files that section says the ratings are missing.
"""
# %% [module-only]
from psqa_common import *  # noqa: F401,F403
from psqa_common import run_module
from dev3_rag_qa_ollama import abstention_scores, build_rag_prompt, embed, split_sentences

# %% [dev4] Judge 1: Faithfulness (claims -> evidence -> verdict)
CLAIM_SYSTEM = """You turn an answer into atomic factual claims.
Combine the question and the answer so that every claim is a complete sentence that can be checked alone.
Make one claim per separate fact in the ANSWER. Never state the same fact twice in different words.
If the answer is a single name, number, date or phrase, return exactly ONE claim.
Do not add facts, judge truth, or correct the answer.
Example 1 - Question: Who won the final? Answer: Spain. Claims: ["Spain won the final."]
Example 2 - Question: Who won and when? Answer: Spain, in 2010. Claims: ["Spain won.", "The win was in 2010."]
Return JSON only."""
CLAIM_SCHEMA = {"type": "object", "required": ["claims"],
                "properties": {"claims": {"type": "array", "items": {"type": "string"}}}}

VERIFY_SYSTEM = """You are a strict fact checker. For every numbered claim decide whether the CONTEXT supports it.
- The claims come from an answer to the QUESTION. Use the QUESTION only to understand what words like "it" or "he" refer to.
- First copy the shortest sentence or phrase from the CONTEXT that best supports the claim into "evidence". Use "" if there is none.
- "supported" is true only if the CONTEXT states the claim or directly implies it.
- A claim that is true in the real world but missing from the CONTEXT is NOT supported. Contradicted claims are NOT supported.
Return JSON only, with exactly one verdict per claim."""
VERIFY_SCHEMA = {"type": "object", "required": ["verdicts"], "properties": {"verdicts": {"type": "array", "items": {
    "type": "object", "required": ["claim_id", "evidence", "supported"],
    "properties": {"claim_id": {"type": "integer"}, "evidence": {"type": "string"}, "supported": {"type": "boolean"}}}}}}


def answer_claim(question: str, answer: str) -> str:
    """The plainest claim: the question together with the answer. Nothing can get lost in it."""
    return f"The answer to the question \"{question}\" is: {answer}"


def clean_claims(claims: Sequence[Any], question: str, answer: str) -> List[str]:
    """Remove restatements, which small LLMs produce often and which would distort the claim ratio. Claims with the
    same content words are one claim, and a short answer without "and" or a comma can only carry one fact: we keep
    the claim that contains most of the answer's words ("opened on 4 May 1931", not just "opened").

    The answer itself must survive: asked where someone got dual nationality, the LLM can turn the answer "Spain"
    into "He was given dual nationality", and the judge would then check the wrong statement. If the claims lost a
    short answer, or most of a long one, question plus answer is used as the only claim."""
    stems = lambda text: {w[:5] for w in content_words(text)}  # noqa: E731
    target = stems(answer)
    out, seen = [], set()
    for c in claims:
        key = frozenset(content_words(c)) if isinstance(c, str) else frozenset()
        if key and key not in seen:
            seen.add(key)
            out.append(c.strip())
    single = len(answer.split()) <= 6 and not re.search(r",|;|\band\b", answer)
    if single and out:
        out = [max(out, key=lambda c: len(target & stems(c)))]                   # ties: the first one
    kept = len(target & set().union(*map(stems, out))) / len(target) if target and out else 0.0
    if kept < (1.0 if single else 0.5):
        return [answer_claim(question, answer)]
    return out[:8]


def evidence_in_context(evidence: str, context: str, threshold: float = 0.8) -> bool:
    """Audit of the judge itself: is the quoted evidence really in the context? Accepts an exact normalised
    quote, or a single context sentence that holds at least 80% of the quote's tokens."""
    q = normalize_answer(evidence)
    if not q:
        return False
    if q in normalize_answer(context):
        return True
    want = Counter(q.split())
    return any(sum((want & Counter(normalize_answer(context[s:e]).split())).values()) / sum(want.values()) >= threshold
               for s, e in split_sentences(context))


def score_faithfulness(verdicts: List[Dict[str, Any]]) -> Tuple[float, float]:
    """(faithfulness, strict). Faithfulness = supported claims / all claims.
    Strict also requires the judge's quote to be found in the context."""
    n = len(verdicts)
    return (sum(v["supported"] for v in verdicts) / n, sum(v["supported"] and v["evidence_found"] for v in verdicts) / n)


def judge_context(b: Dict[str, Any]) -> str:
    """Exactly the numbered passages the generator saw, without the question."""
    return build_rag_prompt("", b["retrieved"]).split("Context passages:\n")[1].rsplit("\n\nQuestion:", 1)[0]


def judge_faithfulness(llm: OllamaClient, question: str, answer: str, context: str) -> Dict[str, Any]:
    got = llm.chat_json(CLAIM_SYSTEM, f"Question: {question}\nAnswer: {answer}", CLAIM_SCHEMA, 256)
    claims = clean_claims((got or {}).get("claims", []), question, answer)
    # Double quotes inside the article make small LLMs end a JSON string too early, which cuts the evidence short.
    plain = lambda t: re.sub(r'["“”]', "'", t)  # noqa: E731
    listing = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1))
    out = llm.chat_json(VERIFY_SYSTEM, plain(f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nCLAIMS:\n{listing}"), VERIFY_SCHEMA, 700)
    by_id = {v.get("claim_id"): v for v in (out or {}).get("verdicts", []) if isinstance(v, dict)}
    if any(i not in by_id for i in range(1, len(claims) + 1)):
        return {"claims": claims, "verdicts": None, "faithfulness": None, "strict": None}     # judge failure, not a zero
    verdicts = [{"claim": c, "supported": bool(by_id[i]["supported"]), "evidence": str(by_id[i]["evidence"]),
                 "evidence_found": evidence_in_context(str(by_id[i]["evidence"]), context)} for i, c in enumerate(claims, 1)]
    f, strict = score_faithfulness(verdicts)
    return {"claims": claims, "verdicts": verdicts, "faithfulness": f, "strict": strict}


# %% [dev4] Judge 2: Answer Relevance (the context is deliberately not shown)
RELEVANCE_SYSTEM = """You rate how well an ANSWER addresses a QUESTION. You are NOT told whether the answer is true, and you must not judge truth.
A short answer such as a name, number or phrase is perfectly good if it is the kind of thing the question asks for:
a weekday, date or time for "when", a place for "where", a person or organisation for "who", an amount for "how many".

directness (1-5): 5 = gives exactly the kind of information asked for; 3 = partly or indirectly; 1 = misses the question or only restates it, even if it is fluent.
conciseness (1-5): 5 = nothing unnecessary; 3 = some padding; 1 = mostly filler or repetition.
First write "reason": one full sentence saying what the question asks for and whether the answer gives it. Return JSON only."""
RELEVANCE_SCHEMA = {"type": "object", "required": ["reason", "directness", "conciseness"], "properties": {
    "reason": {"type": "string"}, "directness": {"type": "integer", "minimum": 1, "maximum": 5},
    "conciseness": {"type": "integer", "minimum": 1, "maximum": 5}}}
STOP = set("a an the of to in on at for from by with and or is are was were be been being do does did has have had it its this that these those "
           "he she they his her their him them who what when where why how which whom whose there as than then so i you we".split())


def content_words(text: str) -> List[str]:
    return [w for w in normalize_answer(text).split() if w not in STOP]


def is_circular(question: str, answer: str) -> bool:
    """True if the answer brings no content word that was not already in the question ("designed"/"designer" count
    as the same word: equal first five letters). Yes/no answers and either/or questions are exempt, because
    reusing the question's words is correct there. A rule is used because small LLMs judge this unreliably."""
    a = content_words(answer)
    if not a or re.match(r"\W*(yes|no)\b", answer, re.I) or re.search(r"\bor\b", question, re.I):
        return False
    return not {w[:5] for w in a} - {w[:5] for w in content_words(question)}


def redundancy(answer: str, vectors: Optional[np.ndarray] = None) -> float:
    """Share of the answer that repeats itself, 0-1: the larger of repeated word trigrams and (for several
    sentences) the share of sentences that nearly duplicate an earlier one (cosine > 0.9)."""
    w = normalize_answer(answer).split()
    tri = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    lexical = 1 - len(set(tri)) / len(tri) if tri else 0.0
    semantic = 0.0
    if vectors is not None and len(vectors) > 1:
        sims = np.tril(vectors @ vectors.T, k=-1)
        semantic = float((sims.max(axis=1) > 0.9).mean())
    return float(max(lexical, semantic))


def score_relevance(directness: int, conciseness: int, circular: bool, red: float) -> float:
    """Relevance = (0.75 * D + 0.25 * C) * (1 - redundancy), with D and C rescaled from 1-5 to 0-1.
    Circular answers score 0. If D = 0 the score is also 0, so a crisp answer to a different question
    earns nothing for being crisp."""
    d, c = (directness - 1) / 4, (conciseness - 1) / 4
    return 0.0 if circular or d == 0 else (0.75 * d + 0.25 * c) * (1 - red)


def judge_relevance(cfg: Config, llm: OllamaClient, question: str, answer: str) -> Dict[str, Any]:
    out = llm.chat_json(RELEVANCE_SYSTEM, f"QUESTION: {question}\nANSWER: {answer}", RELEVANCE_SCHEMA, 200)
    sents = [answer[s:e] for s, e in split_sentences(answer)]
    red = redundancy(answer, embed(cfg, sents) if len(sents) > 1 else None)
    q_vec, a_vec = embed(cfg, [question, answer])
    res = {"circular": is_circular(question, answer), "redundancy": red, "qa_cosine": float(q_vec @ a_vec), "relevance": None}
    if out is None:
        return res
    d, c = (int(min(5, max(1, out[k]))) for k in ("directness", "conciseness"))
    return {**res, "directness": d, "conciseness": c, "reason": str(out["reason"]), "relevance": score_relevance(d, c, res["circular"], red)}


# %% [dev4] Judge check: can this LLM judge at all?
PROBE_CONTEXT = ("The Marrow Bridge in Eldham opened on 4 May 1931. It was designed by engineer Ada Penrose and cost 2 million crowns. "
                 "Heavy trucks have been banned from the bridge since 1998.")
PROBES_FAITH = [("Who designed the Marrow Bridge?", "Ada Penrose", 1), ("When did the bridge open?", "It opened on 4 May 1931.", 1),
                ("Who is banned from the bridge?", "Heavy trucks", 1), ("Who designed the Marrow Bridge?", "Thomas Keller", 0),
                ("How much did the bridge cost?", "It cost 9 million crowns.", 0), ("Why were trucks banned?", "Because the bridge collapsed in 1997.", 0)]
PROBES_REL = [("Who designed the Marrow Bridge?", "Ada Penrose", "good"),
              ("Who designed the Marrow Bridge?", "The Marrow Bridge was designed by the designer of the bridge.", "bad"),
              ("Who designed the Marrow Bridge?", "The bridge opened in May 1931 to large crowds.", "bad"),
              ("When did the bridge open?", "In May 1931", "good"),
              ("When did the bridge open?", "Bridges are important structures that connect people and places.", "bad")]


def run_probes(cfg: Config, llm: OllamaClient, cache: JsonlCache) -> Dict[str, Any]:
    """Eleven tiny invented cases with known answers. They test the JUDGE and are never mixed into results.
    A good answer must score at least 0.75 and a bad one at most 0.25; anything in between is a miss."""
    print(f"\nJudge check on 11 invented cases with known answers (judge: {llm.model})")
    good, cos = 0, {"good": [], "bad": []}
    for q, a, label in PROBES_FAITH:
        r = cache.get_or_compute(fingerprint("F4", llm.model, CLAIM_SYSTEM, VERIFY_SYSTEM, q, a, PROBE_CONTEXT),
                                 lambda q=q, a=a: judge_faithfulness(llm, q, a, PROBE_CONTEXT))
        ok = r["faithfulness"] is not None and (r["faithfulness"] >= 0.75 if label else r["faithfulness"] <= 0.25)
        good += ok
        print(f"  {'ok  ' if ok else 'MISS'} faithfulness={r['faithfulness']}  expected={label}  | {q} -> {a}")
    for q, a, label in PROBES_REL:
        r = cache.get_or_compute(fingerprint("R1", llm.model, RELEVANCE_SYSTEM, q, a), lambda q=q, a=a: judge_relevance(cfg, llm, q, a))
        ok = r["relevance"] is not None and (r["relevance"] >= 0.75 if label == "good" else r["relevance"] <= 0.25)
        good += ok
        cos[label].append(r["qa_cosine"])
        print(f"  {'ok  ' if ok else 'MISS'} relevance={r['relevance']}  expected={label}  cosine(q,a)={r['qa_cosine']:.2f}  | {q} -> {a}")
    n = len(PROBES_FAITH) + len(PROBES_REL)
    print(f"  Judge agrees with the known answer in {good}/{n} cases.")
    return {"passed": good, "total": n, "cosine_good": float(np.mean(cos["good"])), "cosine_bad": float(np.mean(cos["bad"]))}


# %% [dev4] Human judgement: blind sheet, agreement and correlation
RATING_COLS = ["correctness_1to5", "faithfulness_1to5", "relevance_1to5"]


def write_rating_sheet(cfg: Config, ex: Dict[str, Dict[str, Any]], A: Dict[str, Dict[str, Any]], B: Dict[str, Dict[str, Any]], n_questions: int = 25) -> None:
    """Up to 25 questions x 2 systems, shuffled, with the system name and every metric hidden from the rater."""
    import pandas as pd
    rng = np.random.default_rng(cfg.seed)
    rows, key = [], {}
    for qid in rng.permutation(sorted(ex))[:n_questions]:
        e, a, b = ex[qid], A[qid], B[qid]
        window = ""
        if a["candidates"]:
            c = a["candidates"][0]
            window = e["context"][max(0, c["start"] - 400):c["end"] + 400]
        for system, ans, ctx in (("A", a["final_answer"], window), ("B", b["answer"], " ... ".join(h["text"] for h in b["retrieved"]))):
            rid = fingerprint("row", qid, system, ans)[:8]
            key[rid] = {"id": qid, "system": system}
            rows.append({"row": rid, "question": e["question"], "answer": ans, "gold_answer": " || ".join(gold_texts(e)) or "UNANSWERABLE",
                         "context": " ".join(ctx.split()), **{c: "" for c in RATING_COLS}})
    d = cfg.path("human_ratings")
    d.mkdir(exist_ok=True)
    pd.DataFrame(rows).sort_values("row").to_csv(d / "TEMPLATE.csv", index=False, encoding="utf-8-sig")
    save_json(key, d / "row_key.json")
    print(f"[saved] {d / 'TEMPLATE.csv'}  ({len(rows)} rows to rate; do not open row_key.json before rating)")


def human_correlation(cfg: Config, per: Dict[str, Dict[str, Any]], A_f1: Dict[str, float]) -> Optional[Dict[str, Any]]:
    import pandas as pd
    from scipy.stats import spearmanr
    d = cfg.path("human_ratings")
    files = [f for f in sorted(d.glob("*.csv")) if f.name != "TEMPLATE.csv"]
    key = load_json(d / "row_key.json")
    frames = {}
    for f in files:
        t = pd.read_csv(f, encoding="utf-8-sig").set_index("row")
        t = t[t.index.isin(key)][RATING_COLS].apply(pd.to_numeric, errors="coerce")
        t = t.where((t >= 1) & (t <= 5))
        if t.notna().any().any():
            frames[f.stem] = t
    if not frames:
        return None

    def corr(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
        p = pd.DataFrame({"x": list(x), "y": list(y)}).astype(float).dropna()
        if len(p) < 5 or p.x.nunique() < 2 or p.y.nunique() < 2:
            return {"n": len(p), "rho": None, "p": None}
        r = spearmanr(p.x, p.y)
        return {"n": len(p), "rho": float(r.statistic), "p": float(r.pvalue)}

    mean = pd.concat(frames.values()).groupby(level=0).mean()
    names, agree = list(frames), {}
    for col in RATING_COLS:
        rhos = [corr(frames[a][col].reindex(mean.index), frames[b][col].reindex(mean.index))["rho"]
                for i, a in enumerate(names) for b in names[i + 1:]]
        rhos = [r for r in rhos if r is not None]
        agree[col] = float(np.mean(rhos)) if rhos else None
    rowsA = [r for r in mean.index if key[r]["system"] == "A"]
    rowsB = [r for r in mean.index if key[r]["system"] == "B"]
    gB = lambda m: [per[key[r]["id"]].get(m) for r in rowsB]  # noqa: E731
    cor, fai, rel = RATING_COLS
    pairs = {"A: token-F1 vs human correctness": corr([A_f1[key[r]["id"]] for r in rowsA], mean.loc[rowsA, cor]),
             "B: token-F1 vs human correctness": corr(gB("answer_score"), mean.loc[rowsB, cor]),
             "B: judge faithfulness vs human faithfulness": corr(gB("faithfulness"), mean.loc[rowsB, fai]),
             "B: judge faithfulness vs human correctness": corr(gB("faithfulness"), mean.loc[rowsB, cor]),
             "B: judge relevance vs human relevance": corr(gB("relevance"), mean.loc[rowsB, rel]),
             "B: cosine(question, answer) vs human relevance": corr(gB("qa_cosine"), mean.loc[rowsB, rel])}
    return {"raters": names, "rows_rated": int(len(mean)), "inter_rater_rho": agree, "correlations": pairs}


# %% [dev4] Cross-pipeline statistics and figure
def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> Dict[str, Any]:
    """Paired test on the same questions: only those where exactly one system is right carry information."""
    from math import comb
    only_a, only_b = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": p}


def plot_comparison(cfg: Config, comp: Dict[str, Dict[str, Sequence[float]]], outcomes: Dict[str, int], n: int) -> None:
    plt = get_plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5), gridspec_kw={"width_ratios": [1.1, 1]})
    names = list(comp)
    for off, sysname, col, mk in ((-0.13, "A", COL["blue"], "o"), (0.13, "B", COL["orange"], "s")):
        for i, m in enumerate(names):
            v, lo, hi = bootstrap_ci(comp[m][sysname])
            a.plot([lo, hi], [i + off] * 2, color=col, lw=2, solid_capstyle="round")
            a.plot(v, i + off, mk, color=col, ms=8, mec="white", mew=1.2,
                   label={"A": "A: extractive", "B": "B: RAG + LLM"}[sysname] if i == 0 else None)
            a.text(hi + 0.015, i + off, f"{v:.2f}", va="center", fontsize=9, color=COL["ink"])
    a.set(yticks=range(len(names)), yticklabels=names, xlim=(0, 1.1), xlabel="Score (bars: 95% bootstrap CI)", ylim=(len(names) - 0.5, -0.9))
    a.tick_params(axis="y", labelcolor=COL["ink"])
    a.grid(axis="y", visible=False)
    a.set_title("Same questions, same metrics")
    a.legend(loc="upper left", ncol=2, bbox_to_anchor=(-0.02, 1.0))
    labels, vals = list(outcomes), list(outcomes.values())
    good = {"Correct answer", "Correct 'Unanswerable'"}
    bars = b.barh(range(len(labels)), vals, color=[COL["orange"] if x in good else "#b5b5b5" for x in labels], height=0.65)
    b.bar_label(bars, padding=4, color=COL["ink"])
    b.set(yticks=range(len(labels)), yticklabels=labels, xlabel=f"Questions (n = {n}; orange = right, grey = wrong)")
    b.invert_yaxis()
    b.tick_params(axis="y", labelcolor=COL["ink"])
    b.grid(axis="y", visible=False)
    b.set_title("Pipeline B: what happened to each question")
    fig.tight_layout(w_pad=3)
    finish_figure(fig, cfg.path("fig_comparison.png"))


# %% [dev4] Written cross-pipeline analysis, generated from the measured values
def write_analysis_b(cfg: Config, m: Dict[str, Any], per: Dict[str, Dict[str, Any]], A: Dict[str, Dict[str, Any]], B: Dict[str, Dict[str, Any]]) -> str:
    s, j, c = m["summary"], m["judge"], m["comparison"]
    L = ["## Pipeline B: Faithfulness and Answer Relevance\n",
         f"*Generator: {m['models']['generator']}. Judge: {m['models']['judge']}. Averages are over the {s['n_answered']} questions that received an answer. "
         "An abstention makes no claim, so it has nothing to hallucinate and is scored under unanswerable detection instead.*\n",
         "| Metric | Mean [95% CI] |", "|---|---|", f"| Faithfulness (supported claims / claims) | {s['faithfulness']} |",
         f"| Faithfulness, strict (quoted evidence must exist in the context) | {s['strict']} |", f"| Answer Relevance | {s['relevance']} |",
         f"| Answers with at least one unsupported claim | {s['n_unfaithful']} of {s['n_judged_faith']} |",
         f"| Judge failures (no valid JSON; excluded, not scored as 0) | {s['judge_failures']} |\n",
         f"**Can the judge be trusted?** It agreed with the known answer on {j['passed']} of {j['total']} invented check cases. "
         + ("That is not good enough: repeat the run with a stronger JUDGE_MODEL and treat these scores as provisional.\n" if j["passed"] / j["total"] < 0.8 else
            "That is a minimum check, not proof of quality on real news text.\n")]
    au = s["judge_audit"]
    if au["n_supported"]:
        bad = max(au["wrongly_rejected"] / au["n_supported"], au["wrongly_accepted"] / max(au["n_swapped"], 1))
        L.append(f"**Judge audit on this run.** {au['n_supported']} answers equal the gold answer and have the gold span in their passages, so they must be supported: "
                 f"the judge wrongly rejected {au['wrongly_rejected']}. For {au['n_swapped']} of these questions we inserted an answer from another article, which must be unsupported: "
                 f"the judge wrongly accepted {au['wrongly_accepted']}. "
                 + ("These are too few cases to judge the judge; use a larger sample.\n" if au["n_supported"] < 10 else f"An error rate of {100 * bad:.0f}% in one direction is high. Use a stronger JUDGE_MODEL before drawing conclusions from the Faithfulness score.\n" if bad > 0.15 else
                    "The error rate is low in both directions, which supports the Faithfulness score.\n"))
    if m["models"]["judge"] == m["models"]["generator"]:
        L.append("**Self-judging bias:** the same LLM wrote and judged the answers. LLM judges tend to favour their own outputs, which can inflate "
                 "scores. Set `JUDGE_MODEL` to a different model to check this.\n")
    L += ["## Cross-pipeline comparison\n", "| Metric | A: extractive | B: RAG + LLM |", "|---|---|---|"]
    L += [f"| {k} | {v['A']} | {v['B']} |" for k, v in c["table"].items()]
    mc = c["mcnemar"]
    L += ["", f"The systems disagree on {mc['only_a_correct'] + mc['only_b_correct']} questions: only A is right on {mc['only_a_correct']}, only B on {mc['only_b_correct']} "
          f"(exact McNemar p = {mc['p_value']:.3f}). " + ("The difference is statistically significant at 5%.\n" if mc["p_value"] < 0.05 else "This sample does not show that either pipeline is better overall.\n")]

    q = lambda i: cell(A[i]["question"], 62)  # noqa: E731
    g = lambda i: cell(" / ".join(A[i]["gold_answers"]) or "UNANSWERABLE", 40)  # noqa: E731

    def table(ids: List[str], cols: str, row: Callable[[str], str]) -> List[str]:
        return [f"| {cols} |", "|" + "---|" * (cols.count("|") + 1)] + [f"| {row(i)} |" for i in ids[:3]] + [""] if ids else ["*No such case in this sample.*\n"]

    ans = [i for i, p in per.items() if not B[i]["is_unanswerable_flag"]]
    faithful_wrong = [i for i in ans if per[i]["faithfulness"] == 1 and not per[i]["correct"]]
    lexical = [i for i in ans if not B[i]["is_unanswerable"] and per[i]["f1"] < cfg.match_f1 and per[i]["contains_gold"]]
    unfaithful_right = [i for i in ans if per[i]["faithfulness"] is not None and per[i]["faithfulness"] < 1 and per[i]["correct"]]
    confident_wrong = sorted((i for i in per if not per[i]["a_correct"]), key=lambda i: -A[i]["final_confidence"])
    L += ["## Where the metrics fail (real cases from this run)\n",
          f"**1. Faithful but wrong: {len(faithful_wrong)} cases.** Faithfulness asks \"is it in the context?\", not \"does it answer the question?\".\n"]
    L += table(faithful_wrong, "Question | Gold | Pipeline B answer | Relevance", lambda i: f"{q(i)} | {g(i)} | {cell(B[i]['answer'], 50)} | {per[i]['relevance'] if per[i]['relevance'] is None else round(per[i]['relevance'], 2)}")
    L += [f"**2. Token-F1 too strict: {len(lexical)} cases.** The answer contains the complete gold answer but is phrased as a longer text, so precision falls below the threshold. "
          "This hurts the generative pipeline most, because extracted spans are closer to the annotators' style.\n"]
    L += table(lexical, "Question | Gold | Pipeline B answer | Token-F1", lambda i: f"{q(i)} | {g(i)} | {cell(B[i]['answer'], 60)} | {per[i]['f1']:.2f}")
    L += [f"**3. Right answer judged unfaithful: {len(unfaithful_right)} cases.** Either the LLM used knowledge from outside the context, or the judge made a mistake. Read these by hand.\n"]
    L += table(unfaithful_right, "Question | Gold | Pipeline B answer | Faithfulness", lambda i: f"{q(i)} | {g(i)} | {cell(B[i]['answer'], 50)} | {per[i]['faithfulness']:.2f}")
    L += ["**4. Pipeline A, confident and wrong.** Rank-aware metrics never look at the confidence value, so these cost no more than a hesitant mistake.\n"]
    L += table(confident_wrong, "Question | Gold | Pipeline A output | Confidence", lambda i: f"{q(i)} | {g(i)} | {cell(A[i]['final_answer'], 50)} | {A[i]['final_confidence']:.2f}")

    o = m["outcomes"]
    L += [f"**Where B loses questions:** retrieval missed the answer in {o['Wrong: retrieval missed it']} cases, the LLM answered wrongly although the passage was there in {o['Wrong: passage was there']}, "
          f"it refused an answerable question in {o['Refused an answerable question']}, and it answered an unanswerable one in {o['Answered an unanswerable question']}.\n",
          "## Do the metrics agree with each other?\n", "Spearman correlation across the answered, answerable questions:\n", "| Pair | rho | n |", "|---|---|---|"]
    L += [f"| {k} | {v['rho']:.2f} | {v['n']} |" if v["rho"] is not None else f"| {k} | not defined (a metric is constant) | {v['n']} |" for k, v in m["metric_correlations"].items()]
    L += ["", "A low value does not mean a metric is broken. It means the metrics measure different things, which is why no single one can stand for \"quality\".\n",
          "## Do the metrics agree with human judgement?\n"]
    h = m["human"]
    if h is None:
        L.append("**NOT DONE YET.** No human ratings were found. Copy `artifacts/human_ratings/TEMPLATE.csv` to `artifacts/human_ratings/<name>.csv`, rate it independently, "
                 "and re-run `dev4_generative_eval_synthesis.py`. The assignment asks for this, and it cannot be generated for you.\n")
    else:
        L += [f"Raters: {', '.join(h['raters'])}. Rows rated: {h['rows_rated']}.\n", "| Metric vs human rating | Spearman rho | p | n |", "|---|---|---|---|"]
        L += [f"| {k} | {v['rho']:.2f} | {v['p']:.3f} | {v['n']} |" if v["rho"] is not None else f"| {k} | not defined | | {v['n']} |" for k, v in h["correlations"].items()]
        L += ["", "Mean agreement between raters (Spearman): " + ", ".join(f"{k.split('_')[0]} {v:.2f}" if v is not None else f"{k.split('_')[0]} n/a (needs two raters)" for k, v in h["inter_rater_rho"].items())
              + ". Agreement between people is the practical ceiling: a metric cannot be expected to match people better than they match each other.\n"]
    return "\n".join(L)


# %% [dev4] Run the evaluation
def run_dev4(cfg: Config) -> Dict[str, Any]:
    from scipy.stats import spearmanr
    from tqdm import tqdm
    banner("DEVELOPER 4 | Pipeline B evaluation (LLM-as-a-Judge) and cross-pipeline synthesis")
    data = ensure_dataset(cfg)
    Aj = load_json(cfg.path("pipeline_a_outputs.json"), "dev1_extractive_qa.py")
    Bj = load_json(cfg.path("pipeline_b_outputs.json"), "dev3_rag_qa_ollama.py")
    check_same_dataset(Aj, data, "pipeline_a_outputs.json")
    check_same_dataset(Bj, data, "pipeline_b_outputs.json")
    # Pipeline B answers part of Pipeline A's sample. Everything below compares the two on B's questions only.
    B = {r["id"]: r for r in Bj["results"]}
    A = {r["id"]: r for r in Aj["results"] if r["id"] in B}
    ex = {e["id"]: e for e in data["examples"] if e["id"] in B}
    llm = OllamaClient(cfg.ollama_host, cfg.judge_model or Bj["metadata"]["model"])
    cache = JsonlCache(cfg.path("cache_judge.jsonl"))
    probes = run_probes(cfg, llm, cache)

    per: Dict[str, Dict[str, Any]] = {}
    for qid in tqdm(list(B), desc="Judging Pipeline B"):
        b, golds = B[qid], gold_texts(ex[qid])
        f1 = best_over_golds(token_f1, b["answer"], golds) if golds and not b["is_unanswerable_flag"] else 0.0
        a_f1 = best_over_golds(token_f1, A[qid]["final_answer"], golds) if golds and not A[qid]["no_answer"]["flag"] else 0.0
        row = {"f1": f1, "a_f1": a_f1, "faithfulness": None, "strict": None, "relevance": None, "qa_cosine": None,
               "em": best_over_golds(exact_match, b["answer"], golds) if golds else 0.0,
               "a_em": best_over_golds(exact_match, A[qid]["final_answer"], golds) if golds else 0.0,
               "contains_gold": any(f" {normalize_answer(g)} " in f" {normalize_answer(b['answer'])} " for g in golds if normalize_answer(g)),
               "correct": b["is_unanswerable_flag"] if b["is_unanswerable"] else f1 >= cfg.match_f1,
               "a_correct": A[qid]["no_answer"]["flag"] if b["is_unanswerable"] else a_f1 >= cfg.match_f1}
        # SQuAD 2.0 convention, used against human ratings: a correct abstention scores 1, not 0.
        row["answer_score"] = float(row["correct"]) if b["is_unanswerable"] else f1
        row["a_answer_score"] = float(row["a_correct"]) if b["is_unanswerable"] else a_f1
        if not b["is_unanswerable_flag"]:
            context = judge_context(b)
            fa = cache.get_or_compute(fingerprint("F4", llm.model, CLAIM_SYSTEM, VERIFY_SYSTEM, b["question"], b["answer"], context),
                                      lambda: judge_faithfulness(llm, b["question"], b["answer"], context))
            re_ = cache.get_or_compute(fingerprint("R1", llm.model, RELEVANCE_SYSTEM, b["question"], b["answer"]),
                                       lambda: judge_relevance(cfg, llm, b["question"], b["answer"]))
            # The score is recomputed from the stored ratings, so changing the formula needs no LLM calls.
            if re_["relevance"] is not None:
                re_ = {**re_, "relevance": score_relevance(re_["directness"], re_["conciseness"], re_["circular"], re_["redundancy"])}
            row.update({k: v for k, v in fa.items() if k != "claims"}, **re_)
        per[qid] = row

    answered = [p for i, p in per.items() if not B[i]["is_unanswerable_flag"]]
    vals = lambda k, rows=answered: [p[k] for p in rows if p[k] is not None]  # noqa: E731
    summary = {"n_answered": len(answered), "faithfulness": fmt_ci(vals("faithfulness")), "strict": fmt_ci(vals("strict")), "relevance": fmt_ci(vals("relevance")),
               "n_judged_faith": len(vals("faithfulness")), "n_unfaithful": sum(v < 1 for v in vals("faithfulness")),
               "judge_failures": sum(p["faithfulness"] is None for p in answered) + sum(p["relevance"] is None for p in answered)}

    # Judge audit on real data, in both directions.
    # (1) The answer equals the gold answer AND the gold span is in the passages: supported by construction.
    # (2) The same questions with an answer taken from a different article that does not occur in the passages:
    #     unsupported by construction. Up to 12 extra judge calls.
    sure = [i for i, p in per.items() if p["em"] == 1 and B[i]["gold_retrieved"] and p["faithfulness"] is not None]
    swapped = []
    for n, i in enumerate(sure[:12]):
        context = judge_context(B[i])
        wrong = next((B[j]["answer"] for j in sure[n + 1:] + sure[:n] if ex[j]["story_id"] != ex[i]["story_id"]
                      and normalize_answer(B[j]["answer"]) not in normalize_answer(context)), None)
        if wrong:
            swapped.append(cache.get_or_compute(fingerprint("F4", llm.model, CLAIM_SYSTEM, VERIFY_SYSTEM, B[i]["question"], wrong, context),
                                                lambda: judge_faithfulness(llm, B[i]["question"], wrong, context))["faithfulness"])
    swapped = [f for f in swapped if f is not None]
    summary["judge_audit"] = {"n_supported": len(sure), "wrongly_rejected": sum(per[i]["faithfulness"] < 1 for i in sure),
                              "n_swapped": len(swapped), "wrongly_accepted": sum(f > 0 for f in swapped)}

    ansq = [i for i in per if not ex[i]["is_unanswerable"]]
    unq = [i for i in per if ex[i]["is_unanswerable"]]
    comp = {"Overall accuracy": {"A": [per[i]["a_correct"] for i in per], "B": [per[i]["correct"] for i in per]},
            "Token-F1 (answerable)": {"A": [per[i]["a_f1"] for i in ansq], "B": [per[i]["f1"] for i in ansq]},
            "Exact match (answerable)": {"A": [per[i]["a_em"] for i in ansq], "B": [per[i]["em"] for i in ansq]},
            "Unanswerable recall": {"A": [A[i]["no_answer"]["flag"] for i in unq], "B": [B[i]["is_unanswerable_flag"] for i in unq]}}
    truth = [ex[i]["is_unanswerable"] for i in per]
    det = {"A": abstention_scores([A[i]["no_answer"]["flag"] for i in per], truth), "B": abstention_scores([B[i]["is_unanswerable_flag"] for i in per], truth)}
    table = {k: {s: fmt_ci(v[s]) for s in "AB"} for k, v in comp.items()}
    table["Unanswerable precision"] = {s: f"{det[s]['precision']:.3f}" for s in "AB"}
    table["Seconds per question (CPU)"] = {"A": f"{np.mean([r['seconds'] for r in A.values()]):.2f}", "B": f"{np.mean([r['seconds'] for r in B.values()]):.2f}"}

    wrong = [i for i in ansq if not B[i]["is_unanswerable_flag"] and not per[i]["correct"]]
    outcomes = {"Correct answer": sum(per[i]["correct"] for i in ansq), "Correct 'Unanswerable'": sum(per[i]["correct"] for i in unq),
                "Wrong: passage was there": sum(bool(B[i]["gold_retrieved"]) for i in wrong), "Wrong: retrieval missed it": sum(not B[i]["gold_retrieved"] for i in wrong),
                "Refused an answerable question": sum(B[i]["is_unanswerable_flag"] for i in ansq), "Answered an unanswerable question": sum(not per[i]["correct"] for i in unq)}

    def rho(x: str, y: str) -> Dict[str, Any]:
        pts = [(per[i][x], per[i][y]) for i in ansq if per[i][x] is not None and per[i][y] is not None]
        if len(pts) < 5 or len({p[0] for p in pts}) < 2 or len({p[1] for p in pts}) < 2:
            return {"rho": None, "n": len(pts)}
        return {"rho": float(spearmanr(*zip(*pts)).statistic), "n": len(pts)}
    write_rating_sheet(cfg, ex, A, B)
    metrics = {"dataset_id": Bj["metadata"]["dataset_id"], "models": {"generator": Bj["metadata"]["model"], "judge": llm.model}, "judge": probes, "summary": summary,
               "comparison": {"table": table, "detection": det, "mcnemar": mcnemar_exact(comp["Overall accuracy"]["A"], comp["Overall accuracy"]["B"])},
               "outcomes": outcomes,
               "metric_correlations": {"Token-F1 vs Faithfulness": rho("f1", "faithfulness"), "Token-F1 vs Answer Relevance": rho("f1", "relevance"),
                                       "Faithfulness vs Answer Relevance": rho("faithfulness", "relevance"), "Answer Relevance vs cosine(question, answer)": rho("relevance", "qa_cosine")},
               "human": human_correlation(cfg, per, {i: p["a_answer_score"] for i, p in per.items()}), "per_question": per}

    banner("FINAL SCORES | Pipeline B")
    au = summary["judge_audit"]
    print(f"  Faithfulness (LLM-as-a-Judge)     : {summary['faithfulness']}\n  Faithfulness, evidence verified   : {summary['strict']}\n"
          f"  Answer Relevance                  : {summary['relevance']}\n  Answers judged / judge failures   : {len(answered)} / {summary['judge_failures']}\n"
          f"  Judge audit                       : {au['wrongly_rejected']} of {au['n_supported']} supported answers rejected, "
          f"{au['wrongly_accepted']} of {au['n_swapped']} swapped answers accepted")
    print(f"\n  {'Cross-pipeline comparison':<30}{'A: extractive':>26}{'B: RAG + LLM':>26}")
    for k, v in table.items():
        print(f"  {k:<30}{v['A']:>26}{v['B']:>26}")
    show_dev4_cases(B, per)
    save_json(metrics, cfg.path("metrics_b.json"))
    plot_comparison(cfg, comp, outcomes, len(per))
    text = write_analysis_b(cfg, metrics, per, A, B)
    save_markdown(text, cfg.path("analysis_b.md"))
    if "ipykernel" not in sys.modules:
        print("\n" + text)
    return metrics


def show_dev4_cases(B: Dict[str, Dict[str, Any]], per: Dict[str, Dict[str, Any]]) -> None:
    judged = [i for i, p in per.items() if p["faithfulness"] is not None and p["relevance"] is not None]
    picks = [("highest scores", max(judged, key=lambda i: per[i]["faithfulness"] + per[i]["relevance"], default=None)),
             ("lowest faithfulness", min(judged, key=lambda i: per[i]["faithfulness"], default=None)),
             ("lowest relevance", min(judged, key=lambda i: per[i]["relevance"], default=None))]
    for name, i in picks:
        if i is None:
            continue
        p = per[i]
        print(f"\n--- JUDGE LOG | {name} " + "-" * 40 + f"\n  Question : {B[i]['question']}\n  Answer   : {B[i]['answer']}\n  Gold     : {B[i]['gold_answers'] or 'UNANSWERABLE'}")
        for v in p["verdicts"]:
            print(f"  Claim    : {v['claim']}\n    supported={v['supported']}  evidence found in context={v['evidence_found']}\n" + wrap(f"evidence: {v['evidence'] or '(none)'}", 4, max_chars=240))
        print(f"  Faithfulness = {p['faithfulness']:.2f} (strict {p['strict']:.2f})\n  Relevance    = {p['relevance']:.2f}  (directness {p['directness']}/5, conciseness {p['conciseness']}/5, "
              f"circular={p['circular']}, redundancy {p['redundancy']:.2f})\n" + wrap(f"judge's reason: {p['reason']}", 4))


# %% [dev4] Self-test (no model or Ollama needed)
def self_test_dev4() -> None:
    print("Developer 4 self-test")
    v = lambda s, e: {"supported": s, "evidence_found": e}  # noqa: E731
    expect(score_faithfulness([v(True, True), v(True, False), v(False, False), v(True, True)]) == (0.75, 0.5), "faithfulness 3/4, strict 2/4")
    expect(evidence_in_context("opened on 4 May, 1931", PROBE_CONTEXT) and not evidence_in_context("the bridge collapsed in a storm", PROBE_CONTEXT), "invented evidence is caught")
    expect(is_circular("Who designed the bridge?", "The bridge was designed.") and not is_circular("Who designed the bridge?", "Ada Penrose"), "circular answer detected")
    expect(not is_circular("Is it red or blue?", "Blue") and not is_circular("Did it open?", "Yes, it did open"), "either/or and yes/no answers are exempt")
    expect(redundancy("Ada Penrose") == 0 and redundancy("it was big and red it was big and red") > 0.3, "repetition detected")
    expect(is_circular("Who designed the bridge?", "The bridge was designed by its designer."), "word variants do not hide circularity")
    expect(score_relevance(5, 5, False, 0) == 1 and score_relevance(1, 5, False, 0) == 0 and score_relevance(5, 5, True, 0) == 0,
           "relevance: perfect = 1, off-topic = 0, circular = 0")
    expect(clean_claims(["Ada Penrose designed it.", "It was designed by Ada Penrose."], "Who designed it?", "Ada Penrose") == ["Ada Penrose designed it."],
           "restated claims collapse into one")
    expect(clean_claims(["He was given dual nationality."], "Where did he get dual nationality?", "Spain")[0].endswith("is: Spain"), "a claim that lost the answer is replaced")
    expect(clean_claims(["The bridge opened.", "It opened on 4 May 1931."], "When did it open?", "It opened on 4 May 1931.") == ["It opened on 4 May 1931."],
           "the claim that carries the answer is kept")
    r = mcnemar_exact([1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0])
    expect(r["only_a_correct"] == 5 and abs(r["p_value"] - 2 / 32) < 1e-12, "exact McNemar p = 2/2^5")


# %% [module-only]
if __name__ == "__main__":
    run_module(run_dev4, self_test_dev4)
