#!/usr/bin/env python3
"""
Unified stratified NewsQA loader for Assignment-1-PS22 (shared by all developers).

Parses combined-newsqa-data-v1.json, drops badQuestion entries, keeps every annotator
span plus the explicit noAnswer flag, and writes a deterministic stratified sample.

Changes from the loader in our design brief:
  * The article text is NOT stripped before slicing. NewsQA offsets index the raw text,
    so stripping leading whitespace would shift every gold span in that article.
  * After trimming a span, start/end are moved to match the trimmed text, so
    context[start:end] == text always holds (needed for overlap checks).
  * isQuestionBad is parsed defensively in case it is not numeric.
"""
# %% [loader] NewsQA parsing and stratified sampling
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _clean_span(text: str, s: Any, e: Any) -> Optional[Dict[str, Any]]:
    """Slice text[s:e], trim whitespace, and return offsets that match the trimmed text."""
    try:
        s_int, e_int = int(s), int(e)
    except (TypeError, ValueError):
        return None
    if not (0 <= s_int < e_int <= len(text)):
        return None
    raw = text[s_int:e_int]
    span_text = raw.strip()
    if not span_text:
        return None
    start = s_int + (len(raw) - len(raw.lstrip()))
    return {"text": span_text, "start": start, "end": start + len(span_text)}


def _safe_float(x: Any) -> float:
    try:
        return float(x or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _extract_all_valid_spans(q_obj: Dict[str, Any], story_text: str) -> List[Dict[str, Any]]:
    """All distinct spans from consensus, validatedAnswers and raw crowd answers (in that order)."""
    spans: List[Dict[str, Any]] = []
    seen = set()

    def _add(s: Any, e: Any) -> None:
        span = _clean_span(story_text, s, e)
        if span is not None:
            norm = " ".join(span["text"].lower().split())
            if norm not in seen:
                seen.add(norm)
                spans.append(span)

    consensus = q_obj.get("consensus") or {}
    _add(consensus.get("s"), consensus.get("e"))
    for va in q_obj.get("validatedAnswers") or []:
        if isinstance(va, dict):
            _add(va.get("s"), va.get("e"))
    for ans in q_obj.get("answers") or []:
        if not isinstance(ans, dict):
            continue
        if isinstance(ans.get("sourcerAnswers"), list):
            for sa in ans["sourcerAnswers"]:
                if isinstance(sa, dict):
                    _add(sa.get("s"), sa.get("e"))
        else:
            _add(ans.get("s"), ans.get("e"))
    return spans


def load_stratified_newsqa(
    json_path: str = "combined-newsqa-data-v1.json",
    output_path: str = "artifacts/stratified_newsqa_eval.json",
    target_splits: Tuple[str, ...] = ("dev", "test"),
    sample_size: int = 100,
    unanswerable_ratio: float = 0.25,
    max_bad_question_score: float = 0.5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build and save the stratified dataset used by Pipeline A and Pipeline B."""
    src = Path(json_path)
    if not src.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{src.resolve()}'. Place combined-newsqa-data-v1.json there, "
            "or set NEWSQA_JSON=/path/to/combined-newsqa-data-v1.json."
        )
    with src.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    answerable: List[Dict[str, Any]] = []
    unanswerable: List[Dict[str, Any]] = []
    stories: Dict[str, Dict[str, Any]] = {}
    stats = {
        "stories_scanned": 0, "questions_scanned": 0, "filtered_bad_question": 0,
        "filtered_ambiguous_or_invalid": 0, "pool_answerable": 0, "pool_unanswerable": 0,
    }
    allowed = {s.lower() for s in target_splits}

    for story_idx, story in enumerate(raw.get("data", [])):
        split = str(story.get("type", "")).lower()
        if allowed and split not in allowed:
            continue
        text = story.get("text") or ""          # never strip: gold offsets index this exact string
        if not text.strip():
            continue
        story_id = story.get("storyId", f"story_{story_idx}")
        stats["stories_scanned"] += 1

        for q_idx, q_obj in enumerate(story.get("questions") or []):
            stats["questions_scanned"] += 1
            question = (q_obj.get("q") or "").strip()
            consensus = q_obj.get("consensus") or {}
            if (not question or consensus.get("badQuestion") is True
                    or _safe_float(q_obj.get("isQuestionBad")) >= max_bad_question_score):
                stats["filtered_bad_question"] += 1
                continue

            record = {"id": f"{story_id}::q{q_idx}", "story_id": story_id, "split": split,
                      "question": question, "context": text}
            if consensus.get("noAnswer") is True:
                unanswerable.append({**record, "is_unanswerable": True,
                                     "consensus_answer": None, "all_valid_answers": []})
            else:
                span = _clean_span(text, consensus.get("s"), consensus.get("e"))
                if span is None:                # annotators never reached a usable consensus
                    stats["filtered_ambiguous_or_invalid"] += 1
                    continue
                answerable.append({**record, "is_unanswerable": False, "consensus_answer": span,
                                   "all_valid_answers": _extract_all_valid_spans(q_obj, text)})
            stories[story_id] = {"story_id": story_id, "split": split, "text": text}

    stats["pool_answerable"], stats["pool_unanswerable"] = len(answerable), len(unanswerable)

    rng = random.Random(seed)
    rng.shuffle(answerable)
    rng.shuffle(unanswerable)
    n_unans = min(len(unanswerable), int(round(sample_size * unanswerable_ratio)))
    n_ans = min(len(answerable), sample_size - n_unans)
    selected = answerable[:n_ans] + unanswerable[:n_unans]
    rng.shuffle(selected)

    used = sorted({x["story_id"] for x in selected})
    payload = {
        "metadata": {
            "source_file": src.name, "target_splits": list(target_splits), "seed": seed,
            "requested_sample_size": sample_size, "unanswerable_ratio": unanswerable_ratio,
            "total_selected": len(selected), "selected_answerable": n_ans,
            "selected_unanswerable": n_unans,
            "unanswerable_pct": round(100.0 * n_unans / max(len(selected), 1), 2),
            "unique_cnn_articles": len(used), "filtering_stats": stats,
        },
        "examples": selected,
        "rag_documents": [stories[s] for s in used],
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"=== Stratified NewsQA sample ready ({'/'.join(target_splits)}) ===")
    print(json.dumps(payload["metadata"], indent=2))
    print(f"Saved to: {out.resolve()}")
    return payload


# %% [module-only]
if __name__ == "__main__":
    load_stratified_newsqa(
        json_path=os.environ.get("NEWSQA_JSON", "combined-newsqa-data-v1.json"),
        output_path=os.path.join(os.environ.get("ARTIFACTS_DIR", "artifacts"), "stratified_newsqa_eval.json"),
        sample_size=int(os.environ.get("SAMPLE_SIZE", "100")),
    )
