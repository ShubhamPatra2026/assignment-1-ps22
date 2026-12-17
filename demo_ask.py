#!/usr/bin/env python3
"""
DEMO - type a question and see both pipelines answer it (needs one finished run of Developer 1 and Developer 3)

Run:  python demo_ask.py                                         shows the articles you can ask about
      python demo_ask.py "Who was arrested?" --article 3         asks both pipelines about article 3
"""
# %% [module-only]
import argparse

from psqa_common import *  # noqa: F401,F403
from dev1_extractive_qa import ExtractiveQA, rank_candidates
from dev3_rag_qa_ollama import apply_check, build_index, embed, generate

# %% [demo] Ask both pipelines your own question
_DEMO: Dict[str, Any] = {}


def list_articles(cfg: Config, n: int = 10) -> None:
    for i, d in enumerate(ensure_dataset(cfg)["rag_documents"][:n]):
        print(f"  article {i:>2}: {cell(d['text'], 110)}")


def ask(cfg: Config, question: str, article: int = 0) -> Dict[str, Any]:
    """Both pipelines answer one question about one article, with the threshold and temperature fitted in the main run."""
    doc = ensure_dataset(cfg)["rag_documents"][article]
    meta_a = load_json(cfg.path("pipeline_a_outputs.json"), "dev1_extractive_qa.py")["metadata"]
    meta_b = load_json(cfg.path("pipeline_b_outputs.json"), "dev3_rag_qa_ollama.py")["metadata"]
    if "qa" not in _DEMO:
        _DEMO["qa"] = ExtractiveQA(cfg)
    a = rank_candidates(_DEMO["qa"].score_article(question, doc["text"]), meta_a["tau"], meta_a["temperature"], cfg.top_k)
    llm = OllamaClient(cfg.ollama_host, meta_b["model"])
    hits = build_index(cfg, [doc]).search(embed(cfg, [question])[0], cfg.retrieve_k)
    b = apply_check(generate(cfg, llm, JsonlCache(cfg.path("cache_pipeline_b.jsonl")), question, hits), meta_b["check_tau"])
    print(f"\nQuestion  : {question}\nArticle   : {article} | {cell(doc['text'], 90)}")
    print(f"Pipeline A: {a['final_answer']}   (confidence {a['final_confidence']:.3f})")
    for c in a["candidates"][:3]:
        print(f"            {c['rank']}. {cell(c['text'], 60)}  ({c['confidence']:.3f})")
    print(f"Pipeline B: {b['answer']}   (P(not stated) {b['p_not_stated']:.3f}, LLM wrote: {cell(b['raw_response'], 60)})")
    return {"a": a, "b": b}


# %% [module-only]
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--article", type=int, default=0)
    args = ap.parse_args()
    if args.question:
        ask(Config(), args.question, args.article)
    else:
        list_articles(Config())
