"""
Stage 1: Coarse Vision Extraction (chunked).

Splits page images into overlapping windows and runs the Stage 1 prompt
against each chunk.  Returns raw per-chunk results that the merger
combines into a single extraction list.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from VisionOCR.gemini_client import (
    call_gemini_vision_with_usage,
    create_content_cache,
    delete_content_cache,
)
from VisionOCR.logger import log_llm_io
from VisionOCR.pdf_to_images import load_image_bytes
from VisionOCR.prompts.stage1 import build_stage1_prompt, build_stage1_prompt_split

logger = logging.getLogger(__name__)


def chunk_pages(
    page_images: list[dict],
    window_size: int,
    overlap: int,
) -> list[list[dict]]:
    """Split page image descriptors into overlapping windows.

    Parameters
    ----------
    page_images:
        Full ordered list of ``{"page_number": int, "image_path": str}``.
    window_size:
        Maximum number of pages in each chunk.
    overlap:
        Number of pages shared between consecutive chunks.

    Returns
    -------
    List of chunks, each chunk being a list of page-image dicts.
    """
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= window_size:
        raise ValueError("overlap must be smaller than window_size")

    total = len(page_images)
    if total == 0:
        return []

    step = window_size - overlap
    chunks: list[list[dict]] = []
    start = 0

    while start < total:
        end = min(start + window_size, total)
        chunks.append(page_images[start:end])
        if end >= total:
            break
        start += step

    return chunks


def _process_chunk(
    chunk_idx: int,
    chunk: list[dict],
    total_chunks: int,
    slim_questions: list[dict],
    model: str,
    max_tokens: int,
    thinking_budget: int | None = None,
    cache_name: str | None = None,
) -> tuple[int, list[dict], dict | None]:
    """Process a single chunk — designed to run inside a thread pool.

    When *cache_name* is provided, the prompt is split so that the cached
    prefix (instructions + questions) is referenced via the API's
    ``cached_content`` parameter, and only the per-chunk page mapping is
    sent as the request prompt.  Falls back to the full prompt when
    *cache_name* is ``None``.
    """
    page_numbers = [p["page_number"] for p in chunk]
    label = f"Chunk {chunk_idx + 1}/{total_chunks} (pages {page_numbers})"
    logger.info("  %s — sending to LLM …", label)

    if cache_name:
        _prefix, suffix = build_stage1_prompt_split(slim_questions, page_numbers)
        prompt = suffix
    else:
        prompt = build_stage1_prompt(slim_questions, page_numbers)

    images = [load_image_bytes(p["image_path"]) for p in chunk]

    parsed_json, usage = call_gemini_vision_with_usage(
        model=model,
        prompt=prompt,
        images=images,
        max_output_tokens=max_tokens,
        thinking_budget=thinking_budget,
        cached_content=cache_name,
    )

    if isinstance(parsed_json, list):
        response = {"extractions": parsed_json}
    else:
        response = parsed_json

    log_llm_io(
        logger,
        stage="Stage 1",
        label=label,
        model=model,
        prompt=prompt,
        images_count=len(images),
        response=response,
    )

    extractions = response.get("extractions", [])

    for ext in extractions:
        ext.setdefault("is_attempted", True)
        ext["_source_chunk"] = chunk_idx
        ext["_chunk_pages"] = page_numbers

    qnums = [e.get("question_number", "?") for e in extractions]
    logger.info(
        "  %s — found %d attempted answers: Q[%s]",
        label, len(extractions), ", ".join(qnums),
    )

    return chunk_idx, extractions, usage


def run_stage1(
    slim_questions: list[dict],
    page_images: list[dict],
    config: dict,
) -> tuple[list[list[dict]], list[dict]]:
    """Run Stage 1 extraction across all page chunks.

    Parameters
    ----------
    slim_questions:
        The full slim question list.
    page_images:
        All page image descriptors from ``pdf_to_images.convert_pdf_to_images``.
    config:
        Pipeline configuration dict (from ``config.build_config``).

    Returns
    -------
    Tuple of:
    - List of per-chunk extraction lists.
    - Token usage stats per chunk (best-effort; may contain `null` values).
    """
    window_size = config.get("stage1_window_size", 5)
    overlap = config.get("stage1_overlap", 2)
    model = config.get("stage1_model", "gemini-2.5-flash")
    max_tokens = config.get("max_output_tokens", 8192)
    max_workers = config.get("max_parallel_calls", 4)
    thinking_budget = config.get("stage1_thinking_budget")
    use_caching = config.get("enable_context_caching", False)

    chunks = chunk_pages(page_images, window_size, overlap)
    logger.info(
        "Stage 1: %d total pages → %d chunks (window=%d, overlap=%d, parallel=%d)",
        len(page_images), len(chunks), window_size, overlap, max_workers,
    )

    # --- Attempt to create a content cache for the question text prefix ---
    cache_name: str | None = None
    if use_caching and len(chunks) > 1:
        sample_pages = [p["page_number"] for p in chunks[0]]
        prefix, _suffix = build_stage1_prompt_split(slim_questions, sample_pages)
        cache_name = create_content_cache(
            model=model,
            text_content=prefix,
            display_name="visionocr-stage1-questions",
            ttl="600s",
        )
        if cache_name:
            logger.info("Stage 1: using context cache for question prefix")
        else:
            logger.info("Stage 1: context caching unavailable, using full prompts")

    results_by_idx: dict[int, list[dict]] = {}
    usage_by_idx: dict[int, dict | None] = {}

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    _process_chunk,
                    idx, chunk, len(chunks), slim_questions, model, max_tokens,
                    thinking_budget, cache_name,
                ): idx
                for idx, chunk in enumerate(chunks)
            }

            for future in as_completed(futures):
                chunk_idx, extractions, usage = future.result()
                results_by_idx[chunk_idx] = extractions
                usage_by_idx[chunk_idx] = usage
    finally:
        if cache_name:
            delete_content_cache(cache_name)

    all_chunk_results = [results_by_idx[i] for i in range(len(chunks))]
    usage_stats: list[dict] = []
    for i in range(len(chunks)):
        page_numbers = [p["page_number"] for p in chunks[i]]
        usage = usage_by_idx.get(i)
        usage_stats.append(
            {
                "chunk_index": i,
                "pages": page_numbers,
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

    return all_chunk_results, usage_stats
