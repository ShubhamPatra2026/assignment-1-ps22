#!/usr/bin/env python3
"""
DEVELOPER 3 - Pipeline B: generative QA with retrieval (RAG) and a local LLM  [Task 1, 3 marks]

IN   artifacts/stratified_newsqa_eval.json   (built by Developer 1; rebuilt here if missing)
OUT  artifacts/pipeline_b_outputs.json       retrieved chunks, generated answer, "Unanswerable" flag

Run:  ollama serve &   then   ollama pull llama3.1:8b
      python dev3_rag_qa_ollama.py            (self-test, then the pipeline)
      python dev3_rag_qa_ollama.py --self-test

Retrieval scope (RETRIEVAL_SCOPE):
  article (default)  search only the article the question was asked about. NewsQA's "unanswerable" label
                     means "not answerable from THIS article", so this is the setting where it is valid.
  corpus             search every loaded article. Harder, and the label becomes approximate, because
                     another article may contain the answer. Retrieval quality is reported for both.
"""
# %% [module-only]
from psqa_common import *  # noqa: F401,F403
from psqa_common import run_module

# %% [dev3] Sentence-aware overlapping chunks
SENT_END = re.compile(r"(?<=[.!?])[\"'”’)]*\s+(?=[\"'“‘(]?[A-Z0-9])|\n{2,}")


def split_sentences(text: str) -> List[Tuple[int, int]]:
    """Character ranges of sentences. Offsets are kept so a chunk can be checked against the gold span."""
    cuts, spans, pos = [m.span() for m in SENT_END.finditer(text)] + [(len(text), len(text))], [], 0
    for a, b in cuts:
        s, e = pos, a
        while s < e and text[s].isspace():
            s += 1
        if e > s:
            spans.append((s, e))
        pos = b
    return spans


def chunk_document(text: str, count_tokens: Callable[[str], int], max_tokens: int = 120, overlap: int = 30) -> List[Dict[str, Any]]:
    """Pack whole sentences into chunks of at most max_tokens, repeating about `overlap` tokens of trailing
    sentences at the start of the next chunk so an answer near a border keeps its context."""
    units: List[Tuple[int, int, int]] = []
    for s, e in split_sentences(text):
        n = count_tokens(text[s:e])
        if n <= max_tokens:
            units.append((s, e, n))
            continue
        words = [(s + m.start(), s + m.end()) for m in re.finditer(r"\S+", text[s:e])]    # very long sentence
        step = max(1, int(len(words) * max_tokens / n * 0.8))
        for i in range(0, len(words), step):
            a, b = words[i][0], words[min(i + step, len(words)) - 1][1]
            units.append((a, b, count_tokens(text[a:b])))
    chunks, cur, size = [], [], 0
    for u in units:
        if cur and size + u[2] > max_tokens:
            chunks.append({"start": cur[0][0], "end": cur[-1][1]})
            tail, t = [], 0
            while cur and t + cur[-1][2] <= overlap and t + cur[-1][2] + u[2] <= max_tokens:
                t += cur[-1][2]
                tail.insert(0, cur.pop())
            cur, size = tail, t
        cur.append(u)
        size += u[2]
    if cur:
        chunks.append({"start": cur[0][0], "end": cur[-1][1]})
    return [{**c, "text": " ".join(text[c["start"]:c["end"]].split())} for c in chunks]


# %% [dev3] Dense retrieval with NumPy cosine similarity
_EMBEDDER: Dict[str, Any] = {}


def get_embedder(cfg: Config) -> Any:
    if cfg.embed_model not in _EMBEDDER:
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(cfg.threads)
        _EMBEDDER[cfg.embed_model] = SentenceTransformer(cfg.embed_model, device="cpu")
    return _EMBEDDER[cfg.embed_model]


def embed(cfg: Config, texts: List[str]) -> np.ndarray:
    """Unit-length vectors, so a dot product is the cosine similarity."""
    return np.asarray(get_embedder(cfg).encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False))


class DenseIndex:
    """Exact search. A few thousand chunks is one small matrix product; FAISS would add nothing here."""

    def __init__(self, chunks: List[Dict[str, Any]], vectors: np.ndarray):
        self.chunks, self.vectors = chunks, vectors
        self.story = np.array([c["story_id"] for c in chunks])

    def search(self, query_vec: np.ndarray, k: int, story_id: Optional[str] = None) -> List[Dict[str, Any]]:
        sims = self.vectors @ query_vec
        if story_id is not None:
            sims = np.where(self.story == story_id, sims, -np.inf)
        order = np.argsort(-sims, kind="stable")[:k]
        return [{**self.chunks[i], "score": round(float(sims[i]), 4)} for i in order if np.isfinite(sims[i])]


def build_index(cfg: Config, documents: List[Dict[str, Any]]) -> DenseIndex:
    tok = get_embedder(cfg).tokenizer

    def count(t: str) -> int:
        return len(tok.encode(t, add_special_tokens=False, truncation=False, verbose=False))
    chunks = []
    for d in documents:
        for i, c in enumerate(chunk_document(d["text"], count, cfg.chunk_tokens, cfg.chunk_overlap)):
            chunks.append({"chunk_id": f"{d['story_id']}#c{i}", "story_id": d["story_id"], **c})
    return DenseIndex(chunks, embed(cfg, [c["text"] for c in chunks]))


def gold_is_retrieved(ex: Dict[str, Any], hits: List[Dict[str, Any]]) -> Optional[bool]:
    """Does any retrieved chunk fully contain an annotated span? None for unanswerable questions."""
    if ex["is_unanswerable"]:
        return None
    return any(h["story_id"] == ex["story_id"] and h["start"] <= a["start"] and a["end"] <= h["end"]
               for h in hits for a in gold_spans(ex))


def retrieval_report(ex: List[Dict[str, Any]], index: DenseIndex, qvecs: np.ndarray, ks: Sequence[int] = (1, 2, 3, 4, 5, 8)) -> Dict[str, Any]:
    rep: Dict[str, Any] = {}
    for scope in ("article", "corpus"):
        hits = [(e, index.search(v, max(ks), e["story_id"] if scope == "article" else None))
                for e, v in zip(ex, qvecs) if not e["is_unanswerable"]]
        rep[scope] = {str(k): float(np.mean([gold_is_retrieved(e, h[:k]) for e, h in hits])) if hits else None for k in ks}
    return rep


# %% [dev3] Grounded prompt and answer parsing
RAG_SYSTEM = """You answer questions about CNN news articles using ONLY the numbered context passages you are given.

Rules:
1. Use only facts stated in the passages. Never use outside knowledge and never guess.
2. If the passages do not contain the answer, reply with exactly one word: Unanswerable
3. If they do, reply with the shortest complete answer: a name, number, phrase or at most one sentence.
4. Do not repeat the question, explain your reasoning, or mention the passages."""


def build_context(hits: List[Dict[str, Any]]) -> str:
    # Passages from one article are put back into reading order, which helps the LLM resolve "he" or "there".
    ordered = sorted(hits, key=lambda h: (h["story_id"], h["start"]))
    return "Context passages:\n" + "\n\n".join(f"[{i}] {h['text']}" for i, h in enumerate(ordered, 1))


def build_rag_prompt(question: str, hits: List[Dict[str, Any]]) -> str:
    return f"{build_context(hits)}\n\nQuestion: {question}\nAnswer (or Unanswerable):"


def build_check_prompt(question: str, hits: List[Dict[str, Any]]) -> str:
    """The second check. It starts with the same text as the answer prompt, so Ollama reuses what it has already
    read and the check costs little. It does not show the answer: an LLM tends to defend what it just wrote."""
    return f"{build_context(hits)}\n\nQuestion: {question}\nIs the answer to this question stated in the passages? Reply with one word: Yes or No."


SOFT_REFUSAL = re.compile(
    r"^(i (do not|don't|cannot|can't) (know|answer|find|determine)|not (mentioned|stated|specified|provided|enough information)"
    r"|no (answer|information)\b|(there is|there's) no (information|mention|answer)|the (passages?|context|article|text)s? (do|does) not"
    r"|(it|this) is not (mentioned|stated|specified|clear)|insufficient (information|context)|cannot be (determined|answered))", re.I)


def parse_answer(raw: str) -> Dict[str, Any]:
    """Map the LLM output to (answer, flag). 'exact' follows the instruction; 'paraphrased' refuses in other
    words, so it still counts as an abstention but is reported as an instruction-following error."""
    text = re.sub(r"^\s*(answer\s*:)\s*", "", raw.strip(), flags=re.I).strip()
    if re.match(r"^[\W_]*unanswerable\b", text, re.I):
        return {"answer": "Unanswerable", "is_unanswerable_flag": True, "flag_type": "exact"}
    if not text or SOFT_REFUSAL.match(text):
        return {"answer": "Unanswerable", "is_unanswerable_flag": True, "flag_type": "paraphrased"}
    return {"answer": text, "is_unanswerable_flag": False, "flag_type": None}


# %% [dev3] Second check: is the answer stated in the passages at all?
def generate(cfg: Config, llm: OllamaClient, cache: JsonlCache, question: str, hits: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Two requests per question: the answer, and P("not stated") from the second check."""
    prompt, check = build_rag_prompt(question, hits), build_check_prompt(question, hits)
    gen = cache.get_or_compute(fingerprint("B1", llm.model, RAG_SYSTEM, prompt), lambda: llm.chat(RAG_SYSTEM, prompt, max_tokens=96))
    yes = cache.get_or_compute(fingerprint("C1", llm.model, RAG_SYSTEM, check), lambda: llm.yes_probability(RAG_SYSTEM, check))
    parsed = parse_answer(gen["text"])
    return {"raw_response": gen["text"], **parsed, "p_not_stated": 1.0 if parsed["is_unanswerable_flag"] else round(1 - yes["p_yes"], 6),
            "has_logprobs": yes["has_logprobs"], "seconds": round(gen["seconds"] + yes["seconds"], 2),
            "prompt_tokens": gen["prompt_tokens"], "output_tokens": gen["output_tokens"]}


# An answer is dropped if P(not stated) is above tau. Each LLM has its own scale, so tau was fitted per model on
# train-split questions (60 for the 8B model, 100 for the 3B): the value that flags most unanswerable questions
# while at most 10% of the answerable ones are refused.
CHECK_TAU = {"llama3.1:8b": 0.1, "llama3.2:3b": 0.5}


def check_threshold(cfg: Config, model: str) -> float:
    return cfg.check_tau if cfg.check_tau >= 0 else CHECK_TAU.get(model, 0.5)


def apply_check(row: Dict[str, Any], tau: float) -> Dict[str, Any]:
    """Replace an answer by "Unanswerable" if the check says with more than tau that it is not stated."""
    if row["is_unanswerable_flag"] or row["p_not_stated"] <= tau:
        return row
    return {**row, "answer": "Unanswerable", "is_unanswerable_flag": True, "flag_type": "second check"}


# %% [dev3] Run Pipeline B
def abstention_scores(flags: Sequence[bool], truth: Sequence[bool]) -> Dict[str, Any]:
    """Unanswerable-question detection as a binary task (positive class = unanswerable)."""
    tp = sum(f and t for f, t in zip(flags, truth))
    fp = sum(f and not t for f, t in zip(flags, truth))
    fn = sum(t and not f for f, t in zip(flags, truth))
    p, r = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": len(flags) - tp - fp - fn, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0, "accuracy": (len(flags) - fp - fn) / max(len(flags), 1)}


def run_dev3(cfg: Config) -> Dict[str, Any]:
    from tqdm import tqdm
    banner("DEVELOPER 3 | Pipeline B: retrieval-augmented generation with a local LLM")
    if cfg.retrieval_scope not in ("article", "corpus"):
        raise ValueError("RETRIEVAL_SCOPE must be 'article' or 'corpus'")
    data = ensure_dataset(cfg)
    ex = pipeline_b_examples(cfg, data)
    stories = {e["story_id"] for e in ex}
    documents = [d for d in data["rag_documents"] if d["story_id"] in stories]
    llm = OllamaClient(cfg.ollama_host, cfg.ollama_model, cfg.ollama_fallback)     # fail early if Ollama is down
    print(f"[rag] generator: {llm.model} via {llm.host}")
    t0 = time.time()
    index = build_index(cfg, documents)
    qvecs = embed(cfg, [e["question"] for e in ex])
    print(f"[rag] {len(ex)} of {len(data['examples'])} sample questions, {len(documents)} articles -> {len(index.chunks)} chunks, indexed in {time.time() - t0:.1f} s on CPU")
    report = retrieval_report(ex, index, qvecs)
    print("\nRetrieval check: share of answerable questions whose gold span lies inside a retrieved chunk")
    print("  scope     " + "".join(f"  top-{k:<3}" for k in report["article"]))
    for scope, row in report.items():
        print(f"  {scope:<10}" + "".join(f"  {v:.3f} " if v is not None else "  n/a   " for v in row.values()))
    k = str(cfg.retrieve_k)
    if report["article"].get(k) is not None:
        print(f"  Why 'article' is the default: 'unanswerable' in NewsQA means 'not in THIS article'. The price of the harder setting:\n"
              f"  the top {k} passages hold the answer for {report['article'][k]:.0%} of questions within the article, and for {report['corpus'][k]:.0%} across all {len(documents)} articles.")

    cache = JsonlCache(cfg.path("cache_pipeline_b.jsonl"))
    tau = check_threshold(cfg, llm.model)
    print(f"[check] second check on: \"Unanswerable\" if P(not stated) > {tau}")
    results = []
    for e, v in tqdm(list(zip(ex, qvecs)), desc="Pipeline B (generation)"):
        hits = index.search(v, cfg.retrieve_k, e["story_id"] if cfg.retrieval_scope == "article" else None)
        row = generate(cfg, llm, cache, e["question"], hits)
        results.append({"id": e["id"], "question": e["question"], "is_unanswerable": e["is_unanswerable"],
                        "gold_answers": gold_texts(e), "retrieved": hits, "gold_retrieved": gold_is_retrieved(e, hits),
                        **apply_check(row, tau), "flag_without_check": row["is_unanswerable_flag"]})

    truth = [r["is_unanswerable"] for r in results]
    before = abstention_scores([r["flag_without_check"] for r in results], truth)
    det = abstention_scores([r["is_unanswerable_flag"] for r in results], truth)
    payload = {"metadata": {"pipeline": "B-rag", "model": llm.model, "embed_model": cfg.embed_model, "dataset_id": dataset_id(data),
                            "source_file": data["metadata"]["source_file"], "retrieval_scope": cfg.retrieval_scope,
                            "retrieve_k": cfg.retrieve_k, "chunk_tokens": cfg.chunk_tokens, "chunk_overlap": cfg.chunk_overlap,
                            "n_chunks": len(index.chunks), "retrieval_hit_rate": report, "check_tau": tau,
                            "check_auc": auc([r["p_not_stated"] for r in results], truth), "unanswerable_detection": det,
                            "unanswerable_detection_without_check": before},
               "results": results}
    save_json(payload, cfg.path("pipeline_b_outputs.json"))
    show_dev3_cases(results, det, before)
    print(f"  the check's P(not stated) separates the two groups with AUC {payload['metadata']['check_auc']:.2f} (0.50 = guessing, 1.00 = perfect)")
    return payload


def show_dev3_cases(results: List[Dict[str, Any]], det: Dict[str, Any], before: Dict[str, Any]) -> None:
    kinds = [("ANSWERABLE, answered", lambda r: not r["is_unanswerable"] and not r["is_unanswerable_flag"] and best_over_golds(token_f1, r["answer"], r["gold_answers"]) >= 0.5),
             ("UNANSWERABLE, flagged \"Unanswerable\"", lambda r: r["is_unanswerable"] and r["is_unanswerable_flag"]),
             ("ANSWERABLE, wrongly flagged (failure)", lambda r: not r["is_unanswerable"] and r["is_unanswerable_flag"]),
             ("UNANSWERABLE, but answered (failure)", lambda r: r["is_unanswerable"] and not r["is_unanswerable_flag"])]
    for name, test in kinds:
        hits = [r for r in results if test(r)]
        print(f"\n--- TEST CASE | {name} | {len(hits)} of {len(results)} questions " + "-" * 10)
        if not hits:
            print("    (none in this sample)")
            continue
        r = hits[0]
        print(f"  Question           : {r['question']}\n  Retrieved context  :")
        for h in r["retrieved"]:
            print(wrap(f"[cos {h['score']:.3f}] {h['text']}", indent=6, max_chars=10_000))     # in full, so the answer sentence is visible
        print(f"  Ground truth       : {r['gold_answers'] or 'UNANSWERABLE'}")
        print(f"  Gold in context    : {r['gold_retrieved'] if r['gold_retrieved'] is not None else 'n/a'}")
        print(f"  Generated response : {r['raw_response']}")
        print(f"  P(not stated)      : {r['p_not_stated']:.3f}   (second check)\n  Final output       : {r['answer']}")
        print(f"  Unanswerable flag  : {r['is_unanswerable_flag']}" + (f"  ({r['flag_type']})" if r["flag_type"] else ""))
    print("\nUNANSWERABLE FLAG vs GROUND TRUTH")
    print(f"                        flagged   answered\n  truly unanswerable    {det['tp']:>7}   {det['fn']:>8}\n  truly answerable      {det['fp']:>7}   {det['tn']:>8}")
    print(f"  accuracy {det['accuracy']:.3f} | precision {det['precision']:.3f} | recall {det['recall']:.3f} | F1 {det['f1']:.3f}")
    print(f"  the LLM alone, without the second check: {before['tp']} of {before['tp'] + before['fn']} unanswerable flagged, {before['fp']} of {before['fp'] + before['tn']} answerable wrongly flagged")
    soft = sum(r["flag_type"] == "paraphrased" for r in results)
    print(f"  refusals not using the exact word: {soft}\n  mean generation time: {np.mean([r['seconds'] for r in results]):.1f} s per question (CPU)")


# %% [dev3] Self-test (no model or Ollama needed)
def self_test_dev3() -> None:
    print("Developer 3 self-test")
    text = "\n Mr Lee went home. He slept well!\n\n\nThe next day, 40 people came. " + "word " * 60 + "end."
    words = lambda t: len(t.split())  # noqa: E731
    expect([text[a:b] for a, b in split_sentences(text)][:2] == ["Mr Lee went home.", "He slept well!"], "sentence offsets index the raw text")
    ch = chunk_document(text, words, 20, 8)
    expect(max(words(c["text"]) for c in ch) <= 20, "no chunk exceeds the token limit")
    expect(all(w in " ".join(c["text"] for c in ch) for w in ("home.", "40", "end.")), "no text is lost")
    ch2 = chunk_document("A one two. B one two. C one two. D one two.", words, 9, 3)
    expect(ch2[1]["start"] < ch2[0]["end"], "consecutive chunks overlap")
    idx = DenseIndex([{"story_id": "a", "n": 0}, {"story_id": "b", "n": 1}], np.eye(2))
    expect(idx.search(np.array([.6, .8]), 1)[0]["n"] == 1 and idx.search(np.array([.6, .8]), 2, "a")[0]["n"] == 0, "cosine search and article filter")
    for raw, flag in [("Unanswerable", True), ("**Unanswerable.**", True), ("The passages do not say.", True), ("No information is given.", True),
                      ("Barack Obama", False), ("No", False), ("No one was hurt", False), ("It is not guilty", False)]:
        expect(parse_answer(raw)["is_unanswerable_flag"] == flag, f"parse {raw!r} -> flag={flag}")
    row = {"answer": "Paris", "is_unanswerable_flag": False, "flag_type": None, "p_not_stated": 0.7}
    expect(apply_check(row, 0.8) == row and apply_check(row, 0.6)["answer"] == "Unanswerable", "the second check overrides an answer only above tau")
    expect(build_check_prompt("Q?", [{"story_id": "a", "start": 0, "text": "T"}]).startswith(build_context([{"story_id": "a", "start": 0, "text": "T"}])),
           "answer and check share the same beginning")
    d = abstention_scores([True, True, False, False], [True, False, True, False])
    expect((d["tp"], d["fp"], d["fn"], d["tn"]) == (1, 1, 1, 1) and d["f1"] == 0.5, "abstention confusion matrix")


# %% [module-only]
if __name__ == "__main__":
    run_module(run_dev3, self_test_dev3)
