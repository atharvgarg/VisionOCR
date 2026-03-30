"""
Stage 2: Refinement & Validation (batched per cluster).

For each cluster produced by ``clustering.cluster_questions``, sends the
relevant page images alongside the questions and their rough Stage 1
extractions to the LLM for cleaning, validation, sub-part splitting,
and visual description.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from VisionOCR.gemini_client import call_gemini_vision_with_usage
from VisionOCR.logger import log_llm_io
from VisionOCR.pdf_to_images import load_image_bytes
from VisionOCR.prompts.stage2 import build_stage2_prompt

logger = logging.getLogger(__name__)


def _process_cluster(
    cluster_idx: int,
    cluster: dict,
    total_clusters: int,
    slim_by_qn: dict[str, dict],
    page_by_num: dict[int, dict],
    model: str,
    max_tokens: int,
    thinking_budget: int | None = None,
) -> tuple[int, list[dict], dict | None]:
    """Process a single cluster — designed to run inside a thread pool."""
    cluster_questions_raw = cluster["questions"]
    cluster_page_nums = cluster["pages"]

    cluster_slim = []
    for q_result in cluster_questions_raw:
        qn = str(q_result["question_number"])
        slim = slim_by_qn.get(qn)
        if slim:
            cluster_slim.append(slim)

    if not cluster_slim:
        return cluster_idx, [], None

    qnums = [str(q["question_number"]) for q in cluster_slim]
    label = (
        f"Cluster {cluster_idx + 1}/{total_clusters} "
        f"(Q{', Q'.join(qnums)} | pages {cluster_page_nums})"
    )
    logger.info("  %s — sending to LLM …", label)

    prompt = build_stage2_prompt(
        cluster_slim,
        cluster_questions_raw,
        cluster_page_nums,
    )

    images = []
    for pn in cluster_page_nums:
        page_desc = page_by_num.get(pn)
        if page_desc:
            images.append(load_image_bytes(page_desc["image_path"]))

    parsed_json, usage = call_gemini_vision_with_usage(
        model=model,
        prompt=prompt,
        images=images,
        max_output_tokens=max_tokens,
        thinking_budget=thinking_budget,
    )

    if isinstance(parsed_json, list):
        response = {"refinements": parsed_json}
    else:
        response = parsed_json

    log_llm_io(
        logger,
        stage="Stage 2",
        label=label,
        model=model,
        prompt=prompt,
        images_count=len(images),
        response=response,
    )

    refinements = response.get("refinements", [])
    for ref in refinements:
        ref["question_number"] = _normalize_qn(str(ref.get("question_number", "")))

    logger.info(
        "  %s — %d refinements returned",
        label, len(refinements),
    )

    return cluster_idx, refinements, usage


def run_stage2(
    clusters: list[dict],
    slim_questions: list[dict],
    page_images: list[dict],
    config: dict,
) -> tuple[list[dict], list[dict]]:
    """Run Stage 2 refinement across all clusters.

    Parameters
    ----------
    clusters:
        Output of ``clustering.cluster_questions``.
    slim_questions:
        The full slim question list (used to look up question metadata).
    page_images:
        All page image descriptors (keyed by page_number internally).
    config:
        Pipeline configuration dict.

    Returns
    -------
    Tuple of:
    - Flat list of refined extraction dicts, one per question.
    - Token usage stats per cluster (best-effort; may contain `null` values).
    """
    model = config.get("stage2_model", "gemini-2.5-flash")
    max_tokens = config.get("max_output_tokens", 8192)
    max_workers = config.get("max_parallel_calls", 4)
    thinking_budget = config.get("stage2_thinking_budget")

    slim_by_qn = {str(q["question_number"]): q for q in slim_questions}
    page_by_num = {p["page_number"]: p for p in page_images}

    attempted_clusters = [c for c in clusters if c.get("pages")]
    unattempted_clusters = [c for c in clusters if not c.get("pages")]

    logger.info(
        "Stage 2: %d attempted clusters, parallel=%d",
        len(attempted_clusters), max_workers,
    )

    results_by_idx: dict[int, list[dict]] = {}
    usage_by_idx: dict[int, dict | None] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _process_cluster,
                idx, cluster, len(attempted_clusters),
                slim_by_qn, page_by_num, model, max_tokens,
                thinking_budget,
            ): idx
            for idx, cluster in enumerate(attempted_clusters)
        }

        for future in as_completed(futures):
            cluster_idx, refinements, usage = future.result()
            results_by_idx[cluster_idx] = refinements
            usage_by_idx[cluster_idx] = usage

    all_refined: list[dict] = []
    for i in range(len(attempted_clusters)):
        all_refined.extend(results_by_idx.get(i, []))

    for cluster in unattempted_clusters:
        for q_result in cluster["questions"]:
            all_refined.append(_unattempted_refinement(q_result))

    logger.info(
        "Stage 2: processed %d clusters → %d total refined extractions",
        len(attempted_clusters), len(all_refined),
    )

    usage_stats: list[dict] = []
    for i in range(len(attempted_clusters)):
        cluster_pages = attempted_clusters[i].get("pages") or []
        usage = usage_by_idx.get(i)
        usage_stats.append(
            {
                "cluster_index": i,
                "pages": cluster_pages,
                "input_tokens": None if usage is None else usage.get("input_tokens"),
                "output_tokens": None
                if usage is None
                else usage.get("output_tokens"),
                "thinking_tokens": None
                if usage is None
                else usage.get("thinking_tokens"),
                "total_tokens": None if usage is None else usage.get("total_tokens"),
            }
        )

    return all_refined, usage_stats


def _normalize_qn(qn: str) -> str:
    """Strip common prefixes like 'Q' or 'q' the model may add."""
    stripped = qn.strip()
    if stripped.lower().startswith("q") and stripped[1:].strip().isdigit():
        return stripped[1:].strip()
    return stripped


def _unattempted_refinement(merged_result: dict) -> dict:
    """Build a Stage 2-shaped result for an unattempted question."""
    return {
        "question_number": str(merged_result["question_number"]),
        "is_attempted": False,
        "final_answer": None,
        "sub_answers": None,
        "or_branch_attempted": None,
        "pages": [],
        "confidence": 1.0,
        "has_visual_content": False,
        "visual_description": None,
    }
