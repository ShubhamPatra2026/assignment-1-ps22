#!/usr/bin/env python3
"""
DEVELOPER 2 - Pipeline A evaluation, plots and critical analysis  [Task 2 Part I, 2 marks]

IN   artifacts/pipeline_a_outputs.json, artifacts/stratified_newsqa_eval.json
OUT  artifacts/metrics_a.json            every number used below
     artifacts/fig_recall_at_k.png       mandatory plot: Recall@K for K = 1..10 with marginal gains
     artifacts/fig_diagnostics_a.png     reliability curve and rank of the first correct span
     artifacts/analysis_a.md             Critical Analyses 1 and 2, filled with the measured values

Run:  python dev2_extractive_eval_analysis.py            (self-test, then evaluation)
      python dev2_extractive_eval_analysis.py --self-test

Recall@K, MRR and MAP are written from scratch: no sklearn, no evaluate, no ranking library.
"""
# %% [module-only]
from psqa_common import *  # noqa: F401,F403
from psqa_common import run_module


# %% [dev2] Relevance: when does a candidate count as correct?
def is_match(candidate: str, gold: str, mode: str, threshold: float = 0.5) -> bool:
    """mode 'em': equal after normalisation.  mode 'f1': token-F1 >= threshold."""
    if NO_ANSWER in (candidate, gold):
        return candidate == gold
    return bool(exact_match(candidate, gold)) if mode == "em" else token_f1(candidate, gold) >= threshold


def group_golds(golds: Sequence[str], mode: str, threshold: float = 0.5) -> List[List[str]]:
    """Merge annotator spans that are the same answer ("Obama" / "Barack Obama") into one relevant item.

    Without this, two annotators choosing different boundaries would count as two answers to retrieve,
    and a perfect system would be marked down. Golds linked by is_match share a group."""
    groups: List[List[str]] = []
    for g in dict.fromkeys(golds):
        linked = [grp for grp in groups if any(is_match(g, h, mode, threshold) for h in grp)]
        groups = [grp for grp in groups if grp not in linked] + [sum(linked, []) + [g]]
    return groups


def relevance(candidates: Sequence[str], groups: Sequence[Sequence[str]], mode: str,
              threshold: float = 0.5) -> List[set]:
    """For each rank, the set of relevant items (gold-group indices) that the candidate matches."""
    return [{i for i, grp in enumerate(groups) if any(is_match(c, g, mode, threshold) for g in grp)}
            for c in candidates]


# %% [dev2] Rank-aware metrics from scratch
def hit_at_k(rel: Sequence[set], k: int) -> float:
    """Recall@K as used in open-domain QA:  1 if ANY correct answer is in the top K, else 0."""
    return float(any(rel[:k]))


def set_recall_at_k(rel: Sequence[set], n_relevant: int, k: int) -> float:
    """Recall@K as used in IR:  |relevant items found in the top K| / |relevant items|."""
    return len(set().union(*rel[:k])) / n_relevant if n_relevant else 0.0


def reciprocal_rank(rel: Sequence[set]) -> float:
    """RR = 1 / rank of the first correct candidate, or 0 if none is retrieved. MRR is its mean."""
    for rank, r in enumerate(rel, start=1):
        if r:
            return 1.0 / rank
    return 0.0


def average_precision(rel: Sequence[set], n_relevant: int) -> float:
    """AP = (1/R) * sum over ranks k of  Precision(k) * (number of NEW relevant items at k).

    Only a candidate that finds something new counts towards precision. Otherwise ten boundary variants of
    one answer would look like ten successes. With one relevant item per question, AP equals RR."""
    found, useful, total = set(), 0, 0.0
    for k, r in enumerate(rel, start=1):
        new = r - found
        if new:
            useful += 1
            total += (useful / k) * len(new)
            found |= new
    return total / n_relevant if n_relevant else 0.0


def evaluate_rankings(queries: List[Dict[str, Any]], mode: str, k_max: int = 10, threshold: float = 0.5) -> Dict[str, Any]:
    """queries: [{'id', 'candidates': [str], 'golds': [str]}]  ->  per-question values and means."""
    rows = []
    for q in queries:
        groups = group_golds(q["golds"], mode, threshold)
        rel = relevance(q["candidates"][:k_max], groups, mode, threshold)
        rows.append({"id": q["id"], "n_relevant": len(groups),
                     "hit": [hit_at_k(rel, k) for k in range(1, k_max + 1)],
                     "set_recall": [set_recall_at_k(rel, len(groups), k) for k in range(1, k_max + 1)],
                     "rr": reciprocal_rank(rel), "ap": average_precision(rel, len(groups)),
                     "first_rank": next((i + 1 for i, r in enumerate(rel) if r), None)})
    return {"n": len(rows), "recall_at_k": np.mean([r["hit"] for r in rows], axis=0).tolist(),
            "set_recall_at_k": np.mean([r["set_recall"] for r in rows], axis=0).tolist(),
            "mrr": float(np.mean([r["rr"] for r in rows])), "map": float(np.mean([r["ap"] for r in rows])),
            "per_query": rows}


def build_queries(preds: List[Dict[str, Any]], examples: Dict[str, Dict[str, Any]], include_unanswerable: bool,
                  which_golds: str = "confirmed") -> List[Dict[str, Any]]:
    """include_unanswerable=False: answerable questions, spans only (the standard setting).
    include_unanswerable=True : all questions; NO_ANSWER joins the list at its own rank and is the single
    correct item for an unanswerable question, so abstaining is scored by the same three metrics."""
    out = []
    for p in preds:
        cands = [c["text"] for c in p["candidates"]]
        golds = gold_texts(examples[p["id"]], which_golds)
        if include_unanswerable:
            cands.insert(min(p["no_answer"]["rank_among_options"] - 1, len(cands)), NO_ANSWER)
            if p["no_answer"]["rank_among_options"] > len(p["candidates"]) + 1:
                cands.remove(NO_ANSWER)
            golds = golds or [NO_ANSWER]
        elif p["is_unanswerable"]:
            continue
        out.append({"id": p["id"], "candidates": cands, "golds": golds})
    return out


# %% [dev2] Confidence calibration and diminishing returns
def reliability(conf: Sequence[float], correct: Sequence[bool], bins: int = 5) -> Dict[str, Any]:
    """Expected Calibration Error: sum over bins of (n_b / n) * |accuracy_b - mean confidence_b|."""
    c, y = np.asarray(conf, float), np.asarray(correct, float)
    idx = np.minimum((c * bins).astype(int), bins - 1)
    rows = [{"bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}", "n": int((idx == b).sum()),
             "confidence": float(c[idx == b].mean()), "accuracy": float(y[idx == b].mean())}
            for b in range(bins) if (idx == b).any()]
    return {"ece": float(sum(r["n"] * abs(r["accuracy"] - r["confidence"]) for r in rows) / len(c)), "bins": rows}


def diminishing_returns(recall: Sequence[float], epsilon: float = 0.02) -> Dict[str, Any]:
    """Two independent cut-off rules.
    K_gain: smallest K after which the remaining candidates add, on average, less than epsilon recall each. The
            average is used because a single gain is only a few questions: one lucky hit at rank 10 must not move K.
    K_95  : smallest K that reaches 95% of Recall@10."""
    r = np.asarray(recall)
    last = len(r)
    k_gain = next((k for k in range(1, last) if (r[-1] - r[k - 1]) / (last - k) < epsilon - 1e-9), last)
    k_95 = int(np.argmax(r >= 0.95 * r[-1] - 1e-12)) + 1
    return {"marginal_gain": np.diff(r, prepend=0.0).tolist(), "epsilon": epsilon, "k_gain": k_gain, "k_95": k_95,
            "mean_later_gain": float((r[-1] - r[k_gain - 1]) / (last - k_gain)) if k_gain < last else None,
            "recall_at_k_gain": float(r[k_gain - 1]), "share_of_recall10": float(r[k_gain - 1] / r[-1]) if r[-1] else 0.0}


def k_gain_range(hits: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[int, int]:
    """95% bootstrap range of K_gain: how much the cut-off moves if other questions had been drawn."""
    rng, n = np.random.default_rng(seed), len(hits)
    ks = [diminishing_returns(hits[rng.integers(0, n, n)].mean(axis=0))["k_gain"] for _ in range(n_boot)]
    return int(np.percentile(ks, 2.5)), int(np.percentile(ks, 97.5))


def isolate_discrepancies(preds: Dict[str, Dict[str, Any]], ev: Dict[str, Any], contexts: Dict[str, str]) -> Dict[str, Any]:
    """Cases with low Recall@1 but high reciprocal rank. Two situations can produce this:

    near_miss : Recall@1 = 0 and the first correct span is at rank 2 or 3, so RR = 0.50 or 0.33.
                For one question with Recall@1 = 0, RR cannot exceed 1/2, so this is as high as it gets.
                Questions whose final output was "no answer" are listed apart (near_miss_flagged): there the
                user never saw the rank-1 span, and its confidence is low because "no answer" took the probability.
    partial   : RR = 1 but set-Recall@1 < 1, because annotators gave several different answers and one
                candidate cannot cover them all."""
    def around(text: str, c: Dict[str, Any], width: int = 110) -> str:
        before, after = text[max(0, c["start"] - width):c["start"]], text[c["end"]:c["end"] + width]
        return " ".join(f"...{before}[[{c['text']}]]{after}...".split())

    near, flagged, partial = [], [], []
    for row in ev["per_query"]:
        p = preds[row["id"]]
        c = p["candidates"]
        if row["first_rank"] in (2, 3):
            top, first = c[0], c[row["first_rank"] - 1]
            overlap = top["start"] < first["end"] and first["start"] < top["end"]
            (flagged if p["no_answer"]["flag"] else near).append({
                "id": row["id"], "question": p["question"], "golds": p["gold_answers"], "final_output": p["final_answer"],
                "top1": top["text"], "top1_confidence": top["confidence"], "correct": first["text"], "correct_rank": row["first_rank"],
                "correct_confidence": first["confidence"], "no_answer_confidence": p["no_answer"]["confidence"], "rr": row["rr"],
                "ratio": first["confidence"] / max(top["confidence"], 1e-12), "cause": "boundary" if overlap else "distractor",
                "top1_in_article": around(contexts[row["id"]], top), "correct_in_article": around(contexts[row["id"]], first)})
        elif row["rr"] == 1.0 and row["set_recall"][0] < 1.0:
            partial.append({"id": row["id"], "question": p["question"], "golds": p["gold_answers"], "top1": c[0]["text"],
                            "set_recall_at_1": row["set_recall"][0], "rr": 1.0, "n_relevant": row["n_relevant"]})
    for group in (near, flagged):
        group.sort(key=lambda x: -x["ratio"])
    return {"near_miss": near, "near_miss_flagged": flagged, "partial": partial}


# %% [dev2] Plots
def plot_recall(cfg: Config, f1: Dict[str, Any], em: Dict[str, Any], dr: Dict[str, Any]) -> None:
    plt = get_plt()
    k = np.arange(1, len(f1["recall_at_k"]) + 1)
    hits = np.array([r["hit"] for r in f1["per_query"]])
    band = np.array([bootstrap_ci(hits[:, i]) for i in range(len(k))])
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.fill_between(k, band[:, 1], band[:, 2], color=COL["blue"], alpha=0.12, lw=0)
    ax.plot(k, f1["recall_at_k"], "-o", color=COL["blue"], lw=2, ms=7, label=f"Token-F1 ≥ {cfg.match_f1} (band: 95% CI)")
    ax.plot(k, em["recall_at_k"], "-s", color=COL["orange"], lw=2, ms=6, label="Exact match")
    for i, (x, y, g) in enumerate(zip(k, f1["recall_at_k"], dr["marginal_gain"])):
        ax.annotate(f"{y:.2f}" if i == 0 else f"+{g:.3f}", (x, y), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=9, color=COL["ink"], bbox={"fc": "white", "ec": "none", "pad": 0.6, "alpha": 0.85})
    ax.axvline(dr["k_gain"], color=COL["muted"], ls="--", lw=1)
    left = dr["k_gain"] > 6                                    # keep the label inside the plot
    note = "no flattening within the top 10" if dr["k_gain"] == len(k) else f"later candidates add < {dr['epsilon']:.2f} each on average"
    ax.text(dr["k_gain"] + (-0.08 if left else 0.08), 0.03, f"K* = {dr['k_gain']}: {note}", color=COL["muted"], fontsize=10,
            ha="right" if left else "left")
    ax.set(xlabel="K (number of ranked candidates)", ylabel="Recall@K", xticks=k, ylim=(0, 1.05), xlim=(0.6, len(k) + 0.4))
    ax.set_title(f"Pipeline A: Recall@K on {f1['n']} answerable questions\n", pad=2)
    ax.text(0, 1.015, "Labels above the blue line: marginal gain ΔRecall@K", transform=ax.transAxes, color=COL["muted"], fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.08))
    finish_figure(fig, cfg.path("fig_recall_at_k.png"))


def plot_diagnostics(cfg: Config, rel_cal: Dict[str, Any], rel_raw: Dict[str, Any], f1: Dict[str, Any]) -> None:
    plt = get_plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 5))
    a.plot([0, 1], [0, 1], color=COL["muted"], ls="--", lw=1)
    a.text(0.60, 0.665, "perfect calibration", color=COL["muted"], fontsize=9, rotation=41, ha="center", va="center")
    for r, col, mk, name in ((rel_raw, COL["orange"], "s", "Before temperature scaling"),
                             (rel_cal, COL["blue"], "o", "After temperature scaling")):
        a.plot([x["confidence"] for x in r["bins"]], [x["accuracy"] for x in r["bins"]], "-", marker=mk, color=col,
               lw=2, ms=7, label=f"{name} (ECE {r['ece']:.3f})")
    for x in rel_cal["bins"]:
        a.annotate(f"n={x['n']}", (x["confidence"], x["accuracy"]), xytext=(8, -13), textcoords="offset points",
                   fontsize=9, color=COL["muted"])
    a.set(xlabel="Mean confidence of the final output", ylabel="Observed accuracy", xlim=(0, 1.04), ylim=(-0.03, 1.04))
    a.set_title("Is the confidence score honest?")
    a.legend(loc="upper left")
    ranks = [r["first_rank"] for r in f1["per_query"]]
    labels = [str(i) for i in range(1, cfg.top_k + 1)] + ["none"]
    counts = [sum(r == i for r in ranks) for i in range(1, cfg.top_k + 1)] + [sum(r is None for r in ranks)]
    bars = b.bar(labels, counts, color=[COL["blue"]] * cfg.top_k + ["#b5b5b5"], width=0.75)
    b.bar_label(bars, padding=2, color=COL["ink"], fontsize=10)
    b.set(xlabel="Rank of the first correct span ('none' = not in the top 10)", ylabel="Answerable questions")
    b.set_title("Where does the correct span appear?")
    b.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=3)
    finish_figure(fig, cfg.path("fig_diagnostics_a.png"))


# %% [dev2] Written analysis, generated from the measured values
MAIN, RAW_GOLDS = "Answerable | token-F1 | confirmed answers (main)", "Answerable | token-F1 | all raw crowd answers"
ECE_MEANINGFUL = 0.01                            # smaller changes in calibration error are reported as "no difference"


def write_analysis_a(cfg: Config, m: Dict[str, Any], cases: Dict[str, Any], f1: Dict[str, Any], em: Dict[str, Any]) -> str:
    dr, n = m["diminishing_returns"], f1["n"]
    near, flagged, part, conf = cases["near_miss"], cases["near_miss_flagged"], cases["partial"], m["confidence_by_outcome"]
    raw, main = m["settings"][RAW_GOLDS], m["settings"][MAIN]
    r = f1["recall_at_k"]
    boundary = sum(c["cause"] == "boundary" for c in near)
    em_near = sum(q["rr"] == 1.0 and e["rr"] < 1.0 for q, e in zip(f1["per_query"], em["per_query"]))
    late = r[-1] - dr["recall_at_k_gain"]
    lo, hi = m["k_gain_range"]
    if dr["k_gain"] == len(r):
        cutoff = [f"**No cut-off within the top {len(r)}.** The last candidate still adds at least {dr['epsilon']:.2f} recall, so the curve has not flattened "
                  f"and K* = {len(r)} is only the end of the list. 95% of Recall@{len(r)} is reached at K = {dr['k_95']}.\n"]
    else:
        cutoff = [f"**Cut-off: K = {dr['k_gain']}** (95% bootstrap range {lo} to {hi}). After it, the remaining candidates add only {dr['mean_later_gain']:.3f} recall each "
                  f"on average, below our limit of {dr['epsilon']:.2f}. The average is used because one gain in the table is only a few questions. At this point "
                  f"Recall@K is {dr['recall_at_k_gain']:.3f}, which is {100 * dr['share_of_recall10']:.0f}% of Recall@10 ({r[-1]:.3f}). "
                  f"The second rule, 95% of Recall@10, gives K = {dr['k_95']}. "
                  + ("The two rules agree.\n" if dr["k_gain"] == dr["k_95"] else "The rules differ, so treat the cut-off as a range rather than one exact value.\n"),
                  f"- Going from K = {dr['k_gain']} to K = {len(r)} adds {late:.3f} recall, or {round(late * n)} of {n} questions, "
                  f"for {len(r) - dr['k_gain']} more candidates per question that a user or a re-ranker has to read."]
    L = [f"## Critical Analysis 1: diminishing returns\n",
         f"*{n} answerable questions, token-F1 ≥ {cfg.match_f1}. One question is worth {1 / n:.4f} of recall.*\n",
         "| K | " + " | ".join(str(i) for i in range(1, len(r) + 1)) + " |", "|---" * (len(r) + 1) + "|",
         "| Recall@K | " + " | ".join(f"{x:.3f}" for x in r) + " |",
         "| Gain | " + " | ".join(f"+{x:.3f}" for x in dr["marginal_gain"]) + " |\n",
         *cutoff,
         f"- On average, {100 * m['overlap_share_top10']:.0f}% of the candidates at ranks 2-10 overlap the rank-1 span in the article. "
         "Those are new boundaries for the same guess, not new guesses, which is one reason the curve flattens.",
         f"- {sum(q['first_rank'] is None for q in f1['per_query'])} questions have no correct span in the top 10. A larger K within "
         "this range cannot fix them; they need a better reader.\n",
         f"## Critical Analysis 2: low Recall@1 with high MRR\n",
         f"**Overall:** Recall@1 = {r[0]:.3f}, MRR = {f1['mrr']:.3f}. The gap is exactly Σ(k≥2) ΔRecall@k / k = "
         f"{f1['mrr'] - r[0]:.3f}: it is made only of questions whose correct span is ranked second or lower.\n",
         "**A limit worth stating:** for a single question with Recall@1 = 0, the reciprocal rank is at most 1/2. "
         "\"High MRR\" at question level therefore means RR = 0.50 or 0.33 (correct span at rank 2 or 3).\n",
         f"**Which answers count as correct?** The main results accept only answers that at least two people agree on. If every span marked by a "
         f"single crowdworker also counts (including fragments such as \"He\"), Recall@1 changes from {main['recall_at_k'][0]:.3f} to {raw['recall_at_k'][0]:.3f} "
         f"and MAP from {main['map']:.3f} to {raw['map']:.3f}. More accepted answers make a hit easier, which raises Recall@K and MRR, but MAP "
         f"then expects the system to find all of them: {m['golds_per_question']['all']:.2f} distinct answers per question instead of {m['golds_per_question']['confirmed']:.2f}.\n"]
    if near:
        L += [f"**Near misses: {len(near)} of {n} questions** (the system gave the rank-1 span as its answer). {boundary} are *boundary* cases (the rank-1 span overlaps the correct one) "
              f"and {len(near) - boundary} are *distractor* cases (a different place in the article).\n",
              "| Question | Rank-1 output (conf.) | First correct span (rank, conf.) | RR | Cause |", "|---|---|---|---|---|"]
        L += [f"| {cell(c['question'], 60)} | {cell(c['top1'], 45)} ({c['top1_confidence']:.3f}) | {cell(c['correct'], 45)} "
              f"(#{c['correct_rank']}, {c['correct_confidence']:.3f}) | {c['rr']:.2f} | {c['cause']} |" for c in near[:8]]
        L += ["", "**The same cases in the article** (the span is in [[double brackets]]; use these for your own explanation):\n"]
        for c in near[:4]:
            L += [f"- *{cell(c['question'], 120)}*", f"  - rank 1, wrong: {cell(c['top1_in_article'], 330)}",
                  f"  - rank {c['correct_rank']}, correct: {cell(c['correct_in_article'], 330)}"]
        L.append("")
    else:
        L.append("**Near misses: none in this sample** (no answered question has its first correct span at rank 2 or 3).\n")
    if flagged:
        L += [f"**Listed apart: {len(flagged)} more questions with the correct span at rank 2 or 3, where the final output was \"no answer\".** "
              "Their span confidences are close to zero because \"no answer\" took almost all the probability. The mistake is the abstention, not the order of the spans.\n",
              "| Question | Final output (conf.) | Rank-1 span | First correct span (rank) |", "|---|---|---|---|"]
        L += [f"| {cell(c['question'], 60)} | no answer ({c['no_answer_confidence']:.3f}) | {cell(c['top1'], 45)} | {cell(c['correct'], 45)} (#{c['correct_rank']}) |" for c in flagged[:5]]
        L.append("")
    if part:
        L += [f"**Partial coverage: {len(part)} questions** have RR = 1 but set-Recall@1 < 1. The top span is right, but annotators "
              "marked several different answers and one span cannot cover them all. This is a property of the labels, not a model error.\n",
              "| Question | Rank-1 output | Distinct gold answers | Recall@1 (set) |", "|---|---|---|---|"]
        L += [f"| {cell(c['question'], 60)} | {cell(c['top1'], 40)} | {c['n_relevant']} | {c['set_recall_at_1']:.2f} |" for c in part[:5]]
        L.append("")
    if np.isclose(f1["map"], f1["mrr"]):
        L.append("**Why MAP equals MRR here:** once boundary variants are merged, (almost) every question has a single relevant answer, "
                 "and AP with one relevant item is 1/rank, the same as RR. The two separate only when annotators gave different answers; "
                 f"under exact match, where every variant counts separately, MRR = {em['mrr']:.3f} and MAP = {em['map']:.3f}.\n")
    L += ["**What this says about confidence calibration**\n",
          "| Outcome (answerable questions that got an answer) | Questions | Mean rank-1 confidence | Mean ratio conf(rank 2) / conf(rank 1) |", "|---|---|---|---|"]
    L += [f"| {k} | {v['n']} | {v['top1_confidence']:.3f} | {v['ratio_2_to_1']:.2f} |" for k, v in conf.items() if v["n"]]
    a, b = conf["correct at rank 1"], conf["near miss (rank 2-3)"]
    L.append("")
    if a["n"] and b["n"]:
        if b["ratio_2_to_1"] > a["ratio_2_to_1"]:
            L.append(f"- In near misses the runner-up is closer to the winner (ratio {b['ratio_2_to_1']:.2f}, against {a['ratio_2_to_1']:.2f} "
                     "when rank 1 is right). The model is splitting its probability between options, so the *gap* between the first two "
                     "scores carries information that the rank alone hides.")
        else:
            L.append(f"- In near misses the runner-up is not closer to the winner (ratio {b['ratio_2_to_1']:.2f}, against {a['ratio_2_to_1']:.2f} "
                     "when rank 1 is right). The model gives no warning that it is wrong: overconfidence in the order of its candidates.")
    change = m["calibration"]["after"]["ece"] - m["calibration"]["before"]["ece"]
    L += [f"- ECE over all {m['n_all']} questions is {m['calibration']['before']['ece']:.3f} before and {m['calibration']['after']['ece']:.3f} after "
          f"temperature scaling (T = {m['temperature']:.2f}, fitted on separate train-split questions). "
          + (f"The change of {change:+.3f} is negligible: temperature scaling made almost no difference here." if abs(change) < ECE_MEANINGFUL else
             "Scaling reduced the calibration error." if change < 0 else "Scaling made calibration worse on this sample.")
          + " Temperature changes how confident the model sounds; it never changes the ranking, so Recall@K, MRR and MAP stay the same.",
          f"- Exact match turns {em_near} questions that are right at rank 1 under token-F1 into errors or near misses. Those are boundary "
          "disagreements with the annotator, not comprehension failures.",
          f"- With n = {n}, differences of a few points are within noise: Recall@1 = {m['ci']['recall_at_1']}, MRR = {m['ci']['mrr']}, MAP = {m['ci']['map']} (95% bootstrap intervals).\n"]
    d = m["no_answer"]
    L += ["## Limitation: the \"no answer\" flag\n",
          f"The flag catches {d['flagged_unanswerable']} of {d['n_unanswerable']} unanswerable questions and wrongly flags {d['flagged_answerable']} of {d['n_answerable']} answerable ones. "
          f"This is not only a matter of the threshold: the score behind it separates the two groups with AUC = {d['auc']:.2f} (0.50 is guessing, 1.00 is perfect), "
          "so every threshold that catches more unanswerable questions also refuses more answerable ones. The reader learned \"no answer\" from SQuAD 2.0, where unanswerable questions "
          "were written to look answerable from a short paragraph. In NewsQA they were written by people who had seen only the headline and summary, and the article is many times longer. "
          "The labels are also debatable in places, because annotators sometimes disagreed about whether the article answers the question.\n"]
    return "\n".join(L)


# %% [dev2] Run the evaluation
def run_dev2(cfg: Config) -> Dict[str, Any]:
    banner("DEVELOPER 2 | Pipeline A evaluation: Recall@K, MRR and MAP from scratch")
    data = ensure_dataset(cfg)
    A = load_json(cfg.path("pipeline_a_outputs.json"), "dev1_extractive_qa.py")
    check_same_dataset(A, data, "pipeline_a_outputs.json")
    examples = {e["id"]: e for e in data["examples"]}
    preds = {p["id"]: p for p in A["results"]}

    table = {}
    print(f"{'Setting':<52}{'n':>4}{'R@1':>8}{'R@3':>8}{'R@5':>8}{'R@10':>8}{'MRR':>8}{'MAP':>8}")
    for name, mode, unans, golds in [
            (MAIN, "f1", False, "confirmed"),
            ("Answerable | exact match | confirmed answers", "em", False, "confirmed"),
            (RAW_GOLDS, "f1", False, "all"),
            ("Answerable | token-F1 | consensus answer only", "f1", False, "consensus"),
            ("All questions, NO_ANSWER as an option | token-F1", "f1", True, "confirmed")]:
        ev = evaluate_rankings(build_queries(A["results"], examples, unans, golds), mode, cfg.top_k, cfg.match_f1)
        table[name] = ev
        r = ev["recall_at_k"]
        print(f"{name:<52}{ev['n']:>4}{r[0]:>8.3f}{r[2]:>8.3f}{r[4]:>8.3f}{r[9]:>8.3f}{ev['mrr']:>8.3f}{ev['map']:>8.3f}")
    f1, em = list(table.values())[0], list(table.values())[1]
    golds_per_q = {w: float(np.mean([len(group_golds(gold_texts(e, w), "f1", cfg.match_f1)) for e in data["examples"] if not e["is_unanswerable"]]))
                   for w in ("confirmed", "all")}
    print("Confirmed = at least two people agree on the span. Raw crowd answers include fragments that one person marked, which raises\n"
          f"Recall and lowers MAP ({golds_per_q['all']:.2f} distinct answers to find per question instead of {golds_per_q['confirmed']:.2f}).")
    print("\nRecall@K (main setting), K = 1..10:\n  any-correct :", " ".join(f"{x:.3f}" for x in f1["recall_at_k"]),
          "\n  set-recall  :", " ".join(f"{x:.3f}" for x in f1["set_recall_at_k"]))

    # Calibration of the final output over ALL questions (a correct abstention counts as correct).
    def is_right(p: Dict[str, Any]) -> bool:
        if p["no_answer"]["flag"]:
            return p["is_unanswerable"]
        return best_over_golds(token_f1, p["final_answer"], p["gold_answers"]) >= cfg.match_f1
    right = [is_right(p) for p in A["results"]]
    raw_conf = [p["no_answer"]["confidence_uncalibrated"] if p["no_answer"]["flag"] else p["candidates"][0]["confidence_uncalibrated"]
                for p in A["results"]]
    after, before = reliability([p["final_confidence"] for p in A["results"]], right), reliability(raw_conf, right)

    groups = {"correct at rank 1": lambda r: r == 1, "near miss (rank 2-3)": lambda r: r in (2, 3),
              "correct at rank 4-10": lambda r: r is not None and r > 3, "not in the top 10": lambda r: r is None}
    by_outcome = {}
    for name, test in groups.items():                            # only questions that got an answer: see near_miss_flagged
        sel = [preds[q["id"]]["candidates"] for q in f1["per_query"] if test(q["first_rank"]) and not preds[q["id"]]["no_answer"]["flag"]
               and len(preds[q["id"]]["candidates"]) > 1]
        by_outcome[name] = {"n": len(sel), "top1_confidence": float(np.mean([c[0]["confidence"] for c in sel])) if sel else None,
                            "ratio_2_to_1": float(np.mean([np.exp((c[1]["logit"] - c[0]["logit"]) / A["metadata"]["temperature"]) for c in sel])) if sel else None}
    overlaps = [np.mean([c["start"] < cs[0]["end"] and cs[0]["start"] < c["end"] for c in cs[1:]])
                for cs in (p["candidates"] for p in A["results"] if not p["is_unanswerable"]) if len(cs) > 1]

    flags = {u: [p["no_answer"]["flag"] for p in A["results"] if p["is_unanswerable"] == u] for u in (True, False)}
    no_answer = {"flagged_unanswerable": sum(flags[True]), "n_unanswerable": len(flags[True]), "flagged_answerable": sum(flags[False]), "n_answerable": len(flags[False]),
                 "auc": auc([1e3 if p["no_answer"]["null_minus_best"] is None else p["no_answer"]["null_minus_best"] for p in A["results"]], [p["is_unanswerable"] for p in A["results"]])}
    print(f"\nNo-answer flag: {no_answer['flagged_unanswerable']} of {no_answer['n_unanswerable']} unanswerable flagged, {no_answer['flagged_answerable']} of "
          f"{no_answer['n_answerable']} answerable wrongly flagged, AUC of the score = {no_answer['auc']:.3f}")
    cases = isolate_discrepancies(preds, f1, {i: e["context"] for i, e in examples.items()})
    metrics = {"dataset_id": A["metadata"]["dataset_id"], "n_all": len(A["results"]), "temperature": A["metadata"]["temperature"],
               "settings": {k: {kk: vv for kk, vv in v.items() if kk != "per_query"} for k, v in table.items()},
               "ci": {"recall_at_1": fmt_ci([q["hit"][0] for q in f1["per_query"]]), "mrr": fmt_ci([q["rr"] for q in f1["per_query"]]),
                      "map": fmt_ci([q["ap"] for q in f1["per_query"]])},
               "golds_per_question": golds_per_q, "no_answer": no_answer,
               "diminishing_returns": diminishing_returns(f1["recall_at_k"]),
               "k_gain_range": k_gain_range(np.array([q["hit"] for q in f1["per_query"]])), "calibration": {"before": before, "after": after},
               "confidence_by_outcome": by_outcome, "overlap_share_top10": float(np.mean(overlaps)),
               "discrepancy_cases": cases, "per_query": f1["per_query"]}
    print(f"\nMRR = {metrics['ci']['mrr']}   MAP = {metrics['ci']['map']}   (95% bootstrap intervals)")
    print(f"Near-miss cases: {len(cases['near_miss'])} answered, {len(cases['near_miss_flagged'])} flagged as 'no answer'   Partial-coverage cases: {len(cases['partial'])}")
    save_json(metrics, cfg.path("metrics_a.json"))
    plot_recall(cfg, f1, em, metrics["diminishing_returns"])
    plot_diagnostics(cfg, after, before, f1)
    text = write_analysis_a(cfg, metrics, cases, f1, em)
    save_markdown(text, cfg.path("analysis_a.md"))
    if "ipykernel" not in sys.modules:
        print("\n" + text)
    return metrics


# %% [dev2] Unit tests with hand-computed values
def self_test_dev2() -> None:
    print("Developer 2 self-test")
    rel = [set(), {0}, {0}, {1}]                                    # 2 relevant items; first hits at ranks 2 and 4
    expect([hit_at_k(rel, k) for k in (1, 2, 4)] == [0, 1, 1], "Recall@K (any correct)")
    expect([set_recall_at_k(rel, 2, k) for k in (1, 2, 4)] == [0, 0.5, 1.0], "Recall@K (set)")
    expect(reciprocal_rank(rel) == 0.5 and reciprocal_rank([set()]) == 0, "RR = 1/2; RR = 0 when nothing is found")
    expect(abs(average_precision(rel, 2) - (1 / 2 + 2 / 4) / 2) < 1e-12, "AP = (1/2 + 2/4) / 2 = 0.5")
    expect(average_precision([{0}, {0}, {0}], 1) == 1.0, "duplicates of one answer never push AP above 1")
    expect(average_precision([set(), set(), {0}], 1) == reciprocal_rank([set(), set(), {0}]), "one relevant item: AP = RR")
    expect(len(group_golds(["Obama", "Barack Obama", "Paris"], "f1")) == 2, "boundary variants form one relevant item")
    expect(len(group_golds(["Obama", "Barack Obama", "Paris"], "em")) == 3, "exact match keeps them apart")
    rng = np.random.default_rng(0)
    qs = [{"id": i, "golds": ["g"], "candidates": ["g" if j == r else f"x{j}" for j in range(10)]}
          for i, r in enumerate(rng.integers(0, 14, 200))]
    ev = evaluate_rankings(qs, "em")
    h = np.array(ev["recall_at_k"])
    expect(abs(ev["mrr"] - (np.diff(h, prepend=0) / np.arange(1, 11)).sum()) < 1e-12, "identity: MRR = sum over k of gain(k) / k")
    expect(diminishing_returns([.5, .6, .605, .61])["k_gain"] == 2, "diminishing-returns cut-off")
    two = np.cumsum([50, 5, 3, 1, 0, 1, 0, 2, 2, 2]) / 75          # ranks 8-10 each add 2 of 75 questions
    expect(diminishing_returns(two)["k_gain"] == 2, "gains of one or two questions do not move the cut-off")
    expect(diminishing_returns(np.arange(1, 11) / 10)["k_gain"] == 10, "a curve that never flattens has no earlier cut-off")
    expect(abs(reliability([.9, .9, .1, .1], [1, 1, 0, 0])["ece"] - 0.1) < 1e-9, "ECE by hand = 0.1")


# %% [module-only]
if __name__ == "__main__":
    run_module(run_dev2, self_test_dev2)
