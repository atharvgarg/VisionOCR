"""
Merge Stage 1 results from overlapping page chunks into a single
extraction list with one entry per question.

Rules
-----
- If a question appears in multiple chunks: union the page lists and keep
  the extraction that covers more pages (it likely has the fuller text).
- If a question appears in exactly one chunk: take it directly.
- If a question was not found in any chunk: emit an ``is_attempted=False``
  stub so the final output always has every question.
"""

import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


def merge_chunk_results(
    chunk_results: list[list[dict]],
    slim_questions: list[dict],
) -> list[dict]:
    """Merge per-chunk Stage 1 extractions into one list.

    Parameters
    ----------
    chunk_results:
        Output of ``stage1_extract.run_stage1`` — list of per-chunk
        extraction lists.
    slim_questions:
        The full slim question list (used to ensure every question has an
        entry even if not found).

    Returns
    -------
    Flat list of merged extraction dicts, one per question, ordered by
    ``question_number``.
    """
    by_question: dict[str, list[dict]] = defaultdict(list)

    for chunk_extractions in chunk_results:
        for ext in chunk_extractions:
            qn = _normalize_qn(str(ext.get("question_number", "")))
            if qn:
                ext["question_number"] = qn
                by_question[qn].append(ext)

    all_qnums = {str(q["question_number"]) for q in slim_questions}
    merged: list[dict] = []

    for q in slim_questions:
        qn = str(q["question_number"])
        candidates = by_question.get(qn, [])

        if not candidates:
            merged.append(_empty_extraction(qn))
            continue

        attempted = [c for c in candidates if c.get("is_attempted")]
        if not attempted:
            merged.append(_empty_extraction(qn))
            continue

        best = _pick_best(attempted)

        all_pages: set[int] = set()
        has_visual = False
        for c in attempted:
            all_pages.update(c.get("found_on_pages") or [])
            if c.get("has_visual_content"):
                has_visual = True

        or_branch = _resolve_or_branch(attempted, best)

        result = {
            "question_number": qn,
            "is_attempted": True,
            "rough_answer": best.get("rough_answer"),
            "found_on_pages": sorted(all_pages),
            "has_visual_content": has_visual,
            "or_branch_attempted": or_branch,
        }
        merged.append(result)

    found = sum(1 for m in merged if m["is_attempted"])
    logger.info(
        "Merger: %d questions total, %d attempted, %d not found",
        len(merged), found, len(merged) - found,
    )

    return merged


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def _pick_best(candidates: list[dict]) -> dict:
    """Choose the best extraction among overlapping chunk results.

    Heuristic: prefer the candidate that references the most pages
    (likely captured the fullest version of the answer).  On ties, prefer
    the one with a longer rough_answer.
    """
    def _score(c: dict) -> tuple:
        pages = len(c.get("found_on_pages") or [])
        answer_len = len(c.get("rough_answer") or "")
        return (pages, answer_len)

    return max(candidates, key=_score)


def _resolve_or_branch(candidates: list[dict], best: dict) -> str | None:
    """Determine the or_branch_attempted value from multiple chunk candidates.

    Rules:
    - If the rough_answer of the best candidate mentions "both" branches,
      set to None so Stage 2 can decide from the images.
    - If all candidates with a branch value agree, use that value.
    - If candidates disagree (e.g. one says branch_1, another branch_2),
      set to None to let Stage 2 resolve the conflict.
    """
    best_answer = (best.get("rough_answer") or "").lower()
    if "both" in best_answer and "branch" in best_answer:
        return None

    branches = {
        c["or_branch_attempted"]
        for c in candidates
        if c.get("or_branch_attempted")
    }

    if len(branches) == 1:
        return branches.pop()

    if len(branches) > 1:
        return None

    return None


def _normalize_qn(qn: str) -> str:
    """Strip common prefixes like 'Q' or 'q' the model may add."""
    stripped = qn.strip()
    if stripped.lower().startswith("q") and stripped[1:].strip().isdigit():
        return stripped[1:].strip()
    return stripped


def _empty_extraction(question_number: str) -> dict:
    """Return a stub for a question that was not found in any chunk."""
    return {
        "question_number": question_number,
        "is_attempted": False,
        "rough_answer": None,
        "found_on_pages": [],
        "has_visual_content": False,
        "or_branch_attempted": None,
    }
