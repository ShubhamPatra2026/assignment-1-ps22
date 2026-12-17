#!/usr/bin/env python3
"""
DEVELOPER 1 - Data engineering and Pipeline A: extractive QA  [Task 1, 3 marks]

IN   combined-newsqa-data-v1.json
OUT  artifacts/stratified_newsqa_eval.json   evaluation sample (official dev/test)
     artifacts/calibration_newsqa.json       separate sample (official train), used only for calibration
     artifacts/pipeline_a_outputs.json       Top-10 ranked spans + confidence + "no answer" flag

Run:  python dev1_extractive_qa.py            (self-test, then the pipeline)
      python dev1_extractive_qa.py --self-test
"""
# %% [module-only]
from psqa_common import *  # noqa: F401,F403
from psqa_common import run_module

# %% [dev1] Decoding: from start/end logits to ranked spans
import torch


def decode_window(start: np.ndarray, end: np.ndarray, offsets: Sequence[Tuple[int, int]],
                  is_context: np.ndarray, max_answer_tokens: int, n_best: int = 50) -> List[Tuple[float, int, int]]:
    """Best spans of ONE window as (score, char_start, char_end).

    score(i, j) = start_logit[i] + end_logit[j], subject to i <= j < i + max_answer_tokens and both
    tokens lying in the article. All pairs are scored, so no valid span is lost by an early cut-off.
    """
    scores = start[:, None] + end[None, :]
    ok = np.triu(np.ones_like(scores, dtype=bool)) & ~np.triu(np.ones_like(scores, dtype=bool), k=max_answer_tokens)
    ok &= is_context[:, None] & is_context[None, :]
    scores = np.where(ok, scores, -np.inf)
    flat = scores.ravel()
    top = np.argpartition(-flat, min(n_best, flat.size - 1))[:n_best]
    top = top[np.argsort(-flat[top], kind="stable")]
    spans = []
    for idx in top:
        if np.isfinite(flat[idx]):
            i, j = divmod(int(idx), scores.shape[1])
            spans.append((float(flat[idx]), int(offsets[i][0]), int(offsets[j][1])))
    return spans


def whole_words(text: str, s: int, e: int) -> Tuple[int, int]:
    """Widen a span that starts or ends inside a word ("ers Association") or a number ("200" in "1,200").
    Needed because RoBERTa scores sub-word pieces, not words."""
    def joined(i: int) -> bool:                                # is there no word border between text[i - 1] and text[i]?
        if not 0 < i < len(text):
            return False
        a, b = text[i - 1], text[i]
        if a.isalnum() and b.isalnum():
            return True
        return (a in ",." and b.isdigit() and i > 1 and text[i - 2].isdigit()) or (
            b in ",." and a.isdigit() and i + 1 < len(text) and text[i + 1].isdigit())
    while joined(s):
        s -= 1
    while joined(e):
        e += 1
    return s, e


def merge_spans(context: str, spans: Iterable[Tuple[float, int, int]], keep: int = 50) -> List[Dict[str, Any]]:
    """Pool spans from all windows. The same answer text found twice (overlapping windows, or the name
    repeated in the article) is one candidate with its best score, so Top-K holds K different answers.
    Spans are widened to whole words first, so "Bank" cut out of "Bankers" cannot take a place of its own."""
    out, seen = [], set()
    for score, s, e in sorted(spans, key=lambda x: -x[0]):
        raw = context[s:e]
        s, e = s + len(raw) - len(raw.lstrip()), e - (len(raw) - len(raw.rstrip()))
        s, e = whole_words(context, s, e) if s < e else (s, e)
        text = context[s:e]
        s, text = s + len(text) - len(text.lstrip()), text.strip()
        key = normalize_answer(text)
        if key and key not in seen:
            seen.add(key)
            out.append({"text": text, "start": s, "end": s + len(text), "logit": round(score, 4)})
            if len(out) == keep:
                break
    return out


class ExtractiveQA:
    """RoBERTa span extractor with sliding windows over long CNN articles."""

    def __init__(self, cfg: Config):
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        torch.set_num_threads(cfg.threads)
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.qa_model, use_fast=True)
        self.model = AutoModelForQuestionAnswering.from_pretrained(cfg.qa_model).to("cpu").eval()

    def score_article(self, question: str, context: str) -> Dict[str, Any]:
        """Candidate pool and no-answer logit, before any threshold or temperature is applied."""
        c = self.cfg
        enc = self.tokenizer(question, context, truncation="only_second", max_length=c.max_length,
                             stride=c.doc_stride, return_overflowing_tokens=True,
                             return_offsets_mapping=True, padding=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping").tolist()
        enc.pop("overflow_to_sample_mapping")
        starts, ends = [], []
        with torch.inference_mode():
            for b in range(0, enc["input_ids"].shape[0], 8):
                out = self.model(**{k: v[b:b + 8] for k, v in enc.items()})
                starts.append(out.start_logits.float().numpy())
                ends.append(out.end_logits.float().numpy())
        start, end = np.concatenate(starts), np.concatenate(ends)

        spans, nulls = [], []
        for w in range(start.shape[0]):
            is_ctx = np.array([sid == 1 for sid in enc.sequence_ids(w)])
            spans += decode_window(start[w], end[w], offsets[w], is_ctx, c.max_answer_tokens)
            nulls.append(float(start[w][0] + end[w][0]))       # <s> is token 0: the "no answer" position
        # An article is unanswerable only if EVERY window says so, hence the minimum null logit.
        return {"null_logit": round(min(nulls), 4), "n_windows": len(nulls), "spans": merge_spans(context, spans)}


# %% [dev1] No-answer threshold and confidence calibration
def rank_candidates(pool: Dict[str, Any], tau: float, temperature: float, k: int) -> Dict[str, Any]:
    """Turn a raw pool into a ranked list whose probabilities include the "no answer" option.

    NO_ANSWER gets logit (null - tau). It therefore outranks every span exactly when
    null - best_span > tau, so the flag and the confidences can never contradict each other.
        P(option) = exp(logit / T) / sum over {all pooled spans, NO_ANSWER}
    """
    logits = np.array([s["logit"] for s in pool["spans"]] + [pool["null_logit"] - tau])

    def softmax(t: float) -> np.ndarray:
        z = logits / t
        z = np.exp(z - z.max())
        return z / z.sum()

    p, p_raw = softmax(temperature), softmax(1.0)
    cands = [{"rank": i + 1, "text": s["text"], "start": s["start"], "end": s["end"], "logit": s["logit"],
              "confidence": round(float(p[i]), 6), "confidence_uncalibrated": round(float(p_raw[i]), 6)}
             for i, s in enumerate(pool["spans"][:k])]
    flagged = bool(not pool["spans"] or logits[-1] > logits[0])
    return {
        "candidates": cands,
        "no_answer": {"flag": flagged, "null_logit": pool["null_logit"],
                      "null_minus_best": round(float(pool["null_logit"] - logits[0]), 4) if pool["spans"] else None,
                      "confidence": round(float(p[-1]), 6), "confidence_uncalibrated": round(float(p_raw[-1]), 6),
                      "rank_among_options": int((logits[:-1] >= logits[-1]).sum()) + 1},
        "final_answer": "no answer" if flagged else cands[0]["text"],
        "final_confidence": round(float(p[-1] if flagged else p[0]), 6),
    }


def fit_temperature(pools: List[Dict[str, Any]], correct: Callable[[int, Dict[str, Any]], bool], tau: float) -> float:
    """One-parameter temperature scaling: minimise the log-loss of 'the top option is correct'."""
    ok = None
    best_t, best_nll = 1.0, float("inf")
    for t in np.geomspace(0.25, 20, 120):
        ranked = [rank_candidates(p, tau, float(t), 1) for p in pools]
        if ok is None:                                         # T never changes the order, so compute once
            ok = np.array([correct(i, r) for i, r in enumerate(ranked)])
        conf = np.clip([r["final_confidence"] for r in ranked], 1e-6, 1 - 1e-6)
        nll = -np.mean(np.where(ok, np.log(conf), np.log(1 - conf)))
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


# %% [dev1] Run Pipeline A
def score_dataset(cfg: Config, data: Dict[str, Any], label: str, qa_box: Dict[str, Any]) -> List[Dict[str, Any]]:
    from tqdm import tqdm
    cache = JsonlCache(cfg.path("cache_pipeline_a.jsonl"))

    def compute(ex: Dict[str, Any]) -> Dict[str, Any]:
        if "qa" not in qa_box:                                 # load the model only if something is uncached
            print(f"[pipeline A] loading {cfg.qa_model} on CPU ({cfg.threads} threads)")
            qa_box["qa"] = ExtractiveQA(cfg)
        t0 = time.time()
        pool = qa_box["qa"].score_article(ex["question"], ex["context"])
        return {**pool, "seconds": round(time.time() - t0, 3)}

    setting = (cfg.qa_model, cfg.max_length, cfg.doc_stride, cfg.max_answer_tokens)
    return [cache.get_or_compute(fingerprint("A2", setting, ex["question"], ex["context"]), lambda ex=ex: compute(ex))
            for ex in tqdm(data["examples"], desc=f"Pipeline A ({label})")]


def run_dev1(cfg: Config) -> Dict[str, Any]:
    banner("DEVELOPER 1 | Pipeline A: extractive QA with Top-K spans and a no-answer flag")
    data = ensure_dataset(cfg, "eval")
    calib = ensure_dataset(cfg, "calib")
    qa_box: Dict[str, Any] = {}
    calib_pools = score_dataset(cfg, calib, "calibration", qa_box)
    pools = score_dataset(cfg, data, "evaluation", qa_box)

    # Fit tau and T on train-split questions only; the evaluation sample is never looked at.
    cal_ex = calib["examples"]
    tau, temp, calibrated = 0.0, 1.0, False
    if len(cal_ex) >= 20 and len({e["is_unanswerable"] for e in cal_ex}) == 2:
        top = [p["spans"][0]["text"] if p["spans"] else "" for p in calib_pools]
        best = [p["spans"][0]["logit"] if p["spans"] else -1e3 for p in calib_pools]
        f1s = [best_over_golds(token_f1, t, gold_texts(e)) for t, e in zip(top, cal_ex)]
        tau = fit_threshold([p["null_logit"] - b for p, b in zip(calib_pools, best)], f1s,
                            [e["is_unanswerable"] for e in cal_ex])

        def correct(i: int, r: Dict[str, Any]) -> bool:
            if r["no_answer"]["flag"]:
                return cal_ex[i]["is_unanswerable"]
            return f1s[i] >= cfg.match_f1
        temp, calibrated = fit_temperature(calib_pools, correct, tau), True
    else:
        print("[calibration] WARNING: too few calibration questions; using tau=0 and T=1 (uncalibrated).")
    print(f"[calibration] n={len(cal_ex)} train-split questions -> tau={tau:.3f}, temperature={temp:.3f}")

    results = []
    for ex, pool in zip(data["examples"], pools):
        results.append({"id": ex["id"], "question": ex["question"], "is_unanswerable": ex["is_unanswerable"],
                        "gold_answers": gold_texts(ex), "n_windows": pool["n_windows"], "seconds": pool["seconds"],
                        **rank_candidates(pool, tau, temp, cfg.top_k)})
    payload = {"metadata": {"pipeline": "A-extractive", "model": cfg.qa_model, "dataset_id": dataset_id(data),
                            "source_file": data["metadata"]["source_file"], "top_k": cfg.top_k,
                            "max_length": cfg.max_length, "doc_stride": cfg.doc_stride, "tau": tau,
                            "temperature": temp, "calibrated": calibrated, "n_calibration": len(cal_ex)},
               "results": results}
    save_json(payload, cfg.path("pipeline_a_outputs.json"))
    show_dev1_cases(cfg, results)
    return payload


def show_dev1_cases(cfg: Config, results: List[Dict[str, Any]]) -> None:
    """One real test case per outcome type, failures included, for the Part C screenshots.
    Within each type the highest-confidence case is shown."""
    def right(r: Dict[str, Any]) -> bool:
        return best_over_golds(token_f1, r["candidates"][0]["text"], r["gold_answers"]) >= cfg.match_f1
    kinds = [("ANSWERABLE, answered correctly", lambda r: not r["is_unanswerable"] and not r["no_answer"]["flag"] and right(r)),
             ("UNANSWERABLE, correctly flagged", lambda r: r["is_unanswerable"] and r["no_answer"]["flag"]),
             ("ANSWERABLE, wrong span (failure)", lambda r: not r["is_unanswerable"] and not r["no_answer"]["flag"] and not right(r)),
             ("ANSWERABLE, wrongly flagged (failure)", lambda r: not r["is_unanswerable"] and r["no_answer"]["flag"]),
             ("UNANSWERABLE, missed (failure)", lambda r: r["is_unanswerable"] and not r["no_answer"]["flag"])]
    for name, test in kinds:
        hits = [r for r in results if test(r)]
        print(f"\n--- TEST CASE | {name} | {len(hits)} of {len(results)} questions " + "-" * 10)
        if not hits:
            print("    (none in this sample)")
            continue
        r = max(hits, key=lambda x: x["final_confidence"])
        print(f"  Question     : {r['question']}\n  Ground truth : {r['gold_answers'] or 'UNANSWERABLE'}")
        print(f"  Output       : {r['final_answer']}   (confidence {r['final_confidence']:.3f})")
        print(f"  no_answer    : flag={r['no_answer']['flag']}  confidence={r['no_answer']['confidence']:.3f}  "
              f"null-best={r['no_answer']['null_minus_best']}")
        print("  rank  confidence    logit  candidate")
        for c in r["candidates"]:
            print(f"  {c['rank']:>4}  {c['confidence']:>10.4f}  {c['logit']:>7.2f}  {cell(c['text'], 64)}")
    secs = [r["seconds"] for r in results]
    print(f"\nMean latency: {np.mean(secs):.2f} s per question (CPU), {np.mean([r['n_windows'] for r in results]):.1f} windows per article")


# %% [dev1] Self-test (no model needed)
def self_test_dev1() -> None:
    print("Developer 1 self-test")
    off = [(0, 0), (0, 3), (4, 9), (10, 15)]
    s, e = np.array([9., 1., 5., 0.]), np.array([9., 0., 2., 6.])
    ctx = np.array([False, True, True, True])
    spans = decode_window(s, e, off, ctx, 30)
    expect(spans[0] == (11.0, 4, 15), "best span = argmax(start+end) inside the article")
    expect(len(spans) == 6, "only i <= j pairs inside the article are scored")
    expect(decode_window(s, e, off, ctx, 1)[0] == (7.0, 4, 9), "maximum answer length is enforced")
    merged = merge_spans("The Obama and Obama", [(3., 0, 9), (5., 14, 19), (1., 10, 13)])
    expect([m["text"] for m in merged] == ["Obama", "and"], "repeated answers merge into the best-scoring one")
    say = "The Teachers Association paid 1,200 dollars."
    expect([m["text"] for m in merge_spans(say, [(3., 8, 24), (2., 32, 35)])] == ["Teachers Association", "1,200"],
           "spans that start inside a word or number are widened")
    pool = {"null_logit": 4.0, "spans": [{"text": "x", "start": 0, "end": 1, "logit": 5.0},
                                         {"text": "y", "start": 2, "end": 3, "logit": 2.0}]}
    a, b = rank_candidates(pool, 0.0, 2.0, 10), rank_candidates(pool, -2.0, 2.0, 10)
    expect(not a["no_answer"]["flag"] and b["no_answer"]["flag"], "tau moves the no-answer decision")
    expect(abs(sum(c["confidence"] for c in a["candidates"]) + a["no_answer"]["confidence"] - 1) < 1e-5,
           "confidences, including no-answer, sum to 1")
    expect(b["no_answer"]["rank_among_options"] == 1, "a flagged question ranks NO_ANSWER first")
    expect(-4 < fit_threshold([-5, -4, 3, 4], [1, 1, 0, 0], [False, False, True, True]) < 3,
           "the fitted threshold separates the two classes")


# %% [module-only]
if __name__ == "__main__":
    run_module(run_dev1, self_test_dev1)
