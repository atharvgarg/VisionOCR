"""
Pipeline orchestrator – ties every stage together into a single
``run_pipeline`` call.

Flow
----
1. Load questions → slim format
2. Convert PDF → page images
3. Load question images (if any)
4. Stage 1 – chunked coarse extraction
5. Merge chunk results
6. Cluster questions by overlapping pages
7. Stage 2 – batched refinement & validation
8. Assemble final output
9. Save results to disk
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from VisionOCR import config as default_config
from VisionOCR.logger import setup_logging
from VisionOCR.question_loader import (
    build_slim_questions,
    load_question_images,
    load_questions,
)
from VisionOCR.pdf_to_images import convert_pdf_to_images
from VisionOCR.stage1_extract import run_stage1
from VisionOCR.merger import merge_chunk_results
from VisionOCR.clustering import cluster_questions
from VisionOCR.stage2_refine import run_stage2

logger = logging.getLogger(__name__)


def run_pipeline(
    question_paper_path: str,
    answer_pdf_path: str,
    config: dict | None = None,
) -> dict:
    """Execute the full two-stage extraction pipeline.

    Parameters
    ----------
    question_paper_path:
        Path to the question paper JSON.
    answer_pdf_path:
        Path to the student answer-sheet PDF.
    config:
        Configuration dict (from ``config.build_config``).
        Falls back to the module-level defaults when ``None``.

    Returns
    -------
    The final output dict containing ``metadata`` and ``results``.
    """
    cfg = config or default_config.as_dict()
    verbose = cfg.get("verbose", False)
    output_dir = cfg.get("output_dir", "./output")

    log_path = setup_logging(output_dir, verbose=verbose)

    logger.info("=" * 60)
    logger.info("VisionOCR Pipeline – starting")
    logger.info("  Questions : %s", question_paper_path)
    logger.info("  Answer PDF: %s", answer_pdf_path)
    logger.info("  Log file  : %s", log_path)
    logger.info("=" * 60)
    logger.debug("Full config: %s", json.dumps(cfg, indent=2))

    # ------------------------------------------------------------------
    # 1. Load & prepare questions
    # ------------------------------------------------------------------
    logger.info("[1/7] Loading question paper …")
    raw_questions = load_questions(question_paper_path)
    slim_questions = build_slim_questions(raw_questions)
    question_images = load_question_images(
        raw_questions,
        base_path=str(Path(question_paper_path).parent),
    )
    logger.info(
        "  Loaded %d questions (%d with images)",
        len(slim_questions),
        len(question_images),
    )

    # ------------------------------------------------------------------
    # 2. Convert PDF → page images
    # ------------------------------------------------------------------
    logger.info("[2/7] Converting PDF to page images …")
    output_dir = cfg.get("output_dir", "./output")
    images_dir = str(Path(output_dir) / "pages")
    page_images = convert_pdf_to_images(
        answer_pdf_path,
        output_dir=images_dir,
        dpi=cfg.get("image_dpi"),
        image_format=cfg.get("image_format"),
        image_quality=cfg.get("image_quality"),
    )
    logger.info("  Converted %d pages", len(page_images))

    # ------------------------------------------------------------------
    # 3. Stage 1 – coarse extraction
    # ------------------------------------------------------------------
    logger.info("[3/7] Running Stage 1 (coarse extraction) …")
    chunk_results, stage1_usage = run_stage1(slim_questions, page_images, cfg)
    total_found = sum(len(c) for c in chunk_results)
    logger.info(
        "  Stage 1 complete: %d chunks, %d attempted answers found (sparse output)",
        len(chunk_results), total_found,
    )

    # ------------------------------------------------------------------
    # 4. Merge chunk results
    # ------------------------------------------------------------------
    logger.info("[4/7] Merging chunk results …")
    merged = merge_chunk_results(chunk_results, slim_questions)
    attempted_count = sum(1 for m in merged if m["is_attempted"])
    logger.info(
        "  Merged: %d attempted / %d total questions",
        attempted_count, len(merged),
    )

    # ------------------------------------------------------------------
    # 5. Cluster questions by pages
    # ------------------------------------------------------------------
    logger.info("[5/7] Clustering questions by pages …")
    clusters = cluster_questions(
        merged,
        max_questions=cfg.get("stage2_max_questions", 4),
        max_pages=cfg.get("stage2_max_pages", 6),
    )
    logger.info("  Created %d clusters", len(clusters))

    # ------------------------------------------------------------------
    # 6. Stage 2 – refinement
    # ------------------------------------------------------------------
    logger.info("[6/7] Running Stage 2 (refinement & validation) …")
    refined, stage2_usage = run_stage2(clusters, slim_questions, page_images, cfg)
    logger.info("  Stage 2 complete: %d refined extractions", len(refined))

    # ------------------------------------------------------------------
    # 7. Assemble & save output
    # ------------------------------------------------------------------
    logger.info("[7/7] Assembling final output …")
    output = _assemble_output(
        question_paper_path=question_paper_path,
        answer_pdf_path=answer_pdf_path,
        slim_questions=slim_questions,
        refined=refined,
        page_images=page_images,
        cfg=cfg,
        stage1_usage=stage1_usage,
        stage2_usage=stage2_usage,
    )

    output_path = _save_output(output, cfg, answer_pdf_path)
    logger.info("Results saved to: %s", output_path)
    logger.info("=" * 60)
    logger.info("Pipeline complete.")
    logger.info("=" * 60)

    return output


# -------------------------------------------------------------------
# Internal helpers
# -------------------------------------------------------------------

def _assemble_output(
    *,
    question_paper_path: str,
    answer_pdf_path: str,
    slim_questions: list[dict],
    refined: list[dict],
    page_images: list[dict],
    cfg: dict,
    stage1_usage: list[dict] | None,
    stage2_usage: list[dict] | None,
) -> dict:
    """Build the final output dict with metadata + results."""
    refined_by_qn = {str(r["question_number"]): r for r in refined}

    results = []
    for q in slim_questions:
        qn = str(q["question_number"])
        ref = refined_by_qn.get(qn)
        if ref:
            ref["question_type"] = q["question_type"]
            results.append(ref)
        else:
            results.append({
                "question_number": qn,
                "question_type": q["question_type"],
                "is_attempted": False,
                "final_answer": None,
                "sub_answers": None,
                "or_branch_attempted": None,
                "pages": [],
                "confidence": 1.0,
                "has_visual_content": False,
                "visual_description": None,
            })

    def _sum_usage(usages: list[dict] | None) -> dict:
        if not usages:
            return {
                "input_tokens": None,
                "output_tokens": None,
                "thinking_tokens": None,
                "total_tokens": None,
            }
        in_sum = 0
        out_sum = 0
        think_sum = 0
        tot_sum = 0
        in_known = False
        out_known = False
        think_known = False
        tot_known = False
        for u in usages:
            if u.get("input_tokens") is not None:
                in_sum += int(u["input_tokens"])
                in_known = True
            if u.get("output_tokens") is not None:
                out_sum += int(u["output_tokens"])
                out_known = True
            if u.get("thinking_tokens") is not None:
                think_sum += int(u["thinking_tokens"])
                think_known = True
            if u.get("total_tokens") is not None:
                tot_sum += int(u["total_tokens"])
                tot_known = True
        return {
            "input_tokens": in_sum if in_known else None,
            "output_tokens": out_sum if out_known else None,
            "thinking_tokens": think_sum if think_known else None,
            "total_tokens": tot_sum if tot_known else None,
        }

    stage1_summary = _sum_usage(stage1_usage)
    stage2_summary = _sum_usage(stage2_usage)

    return {
        "metadata": {
            "question_paper": os.path.basename(question_paper_path),
            "answer_sheet": os.path.basename(answer_pdf_path),
            "total_questions": len(slim_questions),
            "total_pages": len(page_images),
            "stage1_model": cfg.get("stage1_model", ""),
            "stage2_model": cfg.get("stage2_model", ""),
            "stage1_thinking_budget": cfg.get("stage1_thinking_budget"),
            "stage2_thinking_budget": cfg.get("stage2_thinking_budget"),
            "token_usage": {
                "stage1": {
                    "summary": stage1_summary,
                    "chunks": stage1_usage or [],
                },
                "stage2": {
                    "summary": stage2_summary,
                    "clusters": stage2_usage or [],
                },
            },
            "config": {
                k: v for k, v in cfg.items()
                if k not in ("verbose",)
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        "results": results,
    }


def _save_output(output: dict, cfg: dict, answer_pdf_path: str) -> str:
    """Write the output dict to a JSON file named after the input PDF."""
    output_dir = cfg.get("output_dir", "./output")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    pdf_stem = Path(answer_pdf_path).stem
    output_path = str(Path(output_dir) / f"{pdf_stem}_result.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    return output_path

