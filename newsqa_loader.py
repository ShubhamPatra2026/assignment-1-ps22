#!/usr/bin/env python3
"""
Unified stratified NewsQA loader for Assignment-1-PS22 (shared by all developers).

Parses combined-newsqa-data-v1.json, drops badQuestion entries, keeps every annotator
span plus the explicit noAnswer flag, and writes a deterministic stratified sample.

Notes:
  * Offsets index the raw article text and context[start:end] == text always holds.
  * Every answer span carries "confirmed": True if at least two people agree on it (it is the consensus,
    a validator voted for it, or two crowdworkers chose the same text). A span that only one
    crowdworker marked is kept, but is not used as a correct answer in the main results.
  * The file sometimes stores one answer as two touching pieces ("Manny " + "Pacquiao"). They are joined again.
    About 4% of the answerable dev/test questions would otherwise have half an answer as their consensus.
  * Every example carries "draw_order", so a smaller sample is always the first part of a larger one.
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


def _crowd_answers(q_obj: Dict[str, Any], story_text: str) -> List[List[Tuple[int, int]]]:
    """The spans of each crowdworker, with touching pieces of one answer joined."""
    people = []
    for ans in q_obj.get("answers") or []:
        if not isinstance(ans, dict):
            continue
        marked = ans["sourcerAnswers"] if isinstance(ans.get("sourcerAnswers"), list) else [ans]
        joined: List[Tuple[int, int]] = []
        for s, e in sorted((int(m["s"]), int(m["e"])) for m in marked if isinstance(m, dict) and _clean_span(story_text, m.get("s"), m.get("e"))):
            if joined and not story_text[joined[-1][1]:s].strip():
                joined[-1] = (joined[-1][0], max(joined[-1][1], e))
            else:
                joined.append((s, e))
        people.append(joined)
    return people


def _consensus_span(q_obj: Dict[str, Any], story_text: str) -> Optional[Dict[str, Any]]:
    """The agreed answer. If it is only a piece of a joined answer that at least two people gave, use the joined one."""
    c = q_obj.get("consensus") or {}
    span = _clean_span(story_text, c.get("s"), c.get("e"))
    if span is None:
        return None
    votes: Dict[Tuple[int, int], int] = {}
    for person in _crowd_answers(q_obj, story_text):
        for s, e in person:
            if s <= int(c["s"]) and int(c["e"]) <= e:
                votes[(s, e)] = votes.get((s, e), 0) + 1
    best = max(votes, key=lambda k: votes[k], default=None)
    exact = votes.get((int(c["s"]), int(c["e"])), 0)
    return _clean_span(story_text, *best) if best and votes[best] >= 2 and votes[best] > exact else span


def _extract_all_valid_spans(q_obj: Dict[str, Any], story_text: str) -> List[Dict[str, Any]]:
    """All distinct spans from consensus, validatedAnswers and raw crowd answers (in that order), each marked
    "confirmed" if at least two people agree on it."""
    spans: Dict[str, Dict[str, Any]] = {}
    crowd_votes: Dict[str, int] = {}

    def _add(s: Any, e: Any, confirmed: bool) -> str:
        span = _clean_span(story_text, s, e)
        if span is None:
            return ""
        norm = " ".join(span["text"].lower().split())
        spans.setdefault(norm, {**span, "confirmed": False})
        spans[norm]["confirmed"] |= confirmed
        return norm

    consensus = _consensus_span(q_obj, story_text) or {}
    _add(consensus.get("start"), consensus.get("end"), True)
    for va in q_obj.get("validatedAnswers") or []:
        if isinstance(va, dict):
            _add(va.get("s"), va.get("e"), _safe_float(va.get("count")) >= 1)
    for person in _crowd_answers(q_obj, story_text):
        for norm in {_add(s, e, False) for s, e in person} - {""}:
            crowd_votes[norm] = crowd_votes.get(norm, 0) + 1        # one vote per crowdworker
    for norm, votes in crowd_votes.items():
        spans[norm]["confirmed"] |= votes >= 2
    return list(spans.values())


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
                span = _consensus_span(q_obj, text)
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
    for pool in (answerable, unanswerable):
        for order, record in enumerate(pool):
            record["draw_order"] = order
    n_unans = min(len(unanswerable), int(round(sample_size * unanswerable_ratio)))
    n_ans = min(len(answerable), sample_size - n_unans)
    selected = answerable[:n_ans] + unanswerable[:n_unans]
    rng.shuffle(selected)

    used = sorted({x["story_id"] for x in selected})
    payload = {
        "metadata": {
            "source_file": src.name, "target_splits": list(target_splits), "seed": seed,
            "format": 3, "requested_sample_size": sample_size, "unanswerable_ratio": unanswerable_ratio,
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
        sample_size=int(os.environ.get("SAMPLE_SIZE", "500")),
    )
