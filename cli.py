"""
CLI entry point for the VisionOCR pipeline.

Usage examples::

    # Minimal
    python -m VisionOCR.cli --questions paper.json --pdf answer.pdf

    # With overrides
    python -m VisionOCR.cli \\
        --questions paper.json \\
        --pdf answer.pdf \\
        --output ./results \\
        --stage1-window 6 \\
        --stage1-overlap 2 \\
        --stage2-max-questions 5 \\
        --stage2-max-pages 8 \\
        --verbose
"""

import argparse
import sys

from VisionOCR.config import build_config
from VisionOCR.pipeline import run_pipeline


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="visionocr",
        description="Two-stage answer extraction pipeline for student answer sheets.",
    )

    # Required
    parser.add_argument(
        "--questions", "-q",
        required=True,
        help="Path to the question paper JSON file.",
    )
    parser.add_argument(
        "--pdf", "-p",
        required=True,
        help="Path to the student answer-sheet PDF.",
    )

    # Output
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output directory (default: ./output).",
    )

    # Model overrides
    parser.add_argument(
        "--stage1-model",
        default=None,
        help="Gemini model for Stage 1 (default: gemini-2.5-flash).",
    )
    parser.add_argument(
        "--stage2-model",
        default=None,
        help="Gemini model for Stage 2 (default: gemini-2.5-flash).",
    )

    # Stage 1 tuning
    parser.add_argument(
        "--stage1-window",
        type=int,
        default=None,
        help="Pages per Stage 1 chunk (default: 5).",
    )
    parser.add_argument(
        "--stage1-overlap",
        type=int,
        default=None,
        help="Overlap pages between Stage 1 chunks (default: 2).",
    )

    # Stage 2 tuning
    parser.add_argument(
        "--stage2-max-questions",
        type=int,
        default=None,
        help="Max questions per Stage 2 batch (default: 4).",
    )
    parser.add_argument(
        "--stage2-max-pages",
        type=int,
        default=None,
        help="Max pages per Stage 2 batch (default: 6).",
    )

    # Image settings
    parser.add_argument(
        "--dpi",
        type=int,
        default=None,
        help="Image DPI for PDF conversion (default: 150).",
    )
    parser.add_argument(
        "--image-quality",
        type=int,
        default=None,
        help="JPEG quality for PDF conversion (default: 85).",
    )

    # Thinking budget
    parser.add_argument(
        "--stage1-thinking-budget",
        type=int,
        default=None,
        help="Thinking token budget for Stage 1 (0=disable, -1=unlimited, default: 0).",
    )
    parser.add_argument(
        "--stage2-thinking-budget",
        type=int,
        default=None,
        help="Thinking token budget for Stage 2 (0=disable, -1=unlimited, default: 2048).",
    )

    # Context caching
    parser.add_argument(
        "--no-cache",
        action="store_true",
        default=False,
        help="Disable explicit context caching for Stage 1.",
    )

    # Parallelism
    parser.add_argument(
        "--parallel",
        type=int,
        default=None,
        help="Max parallel LLM calls per stage (default: 4).",
    )

    # Misc
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=False,
        help="Enable detailed logging.",
    )

    args = parser.parse_args(argv)

    s1_tb = args.stage1_thinking_budget
    if s1_tb is not None:
        s1_tb = None if s1_tb == -1 else s1_tb
    s2_tb = args.stage2_thinking_budget
    if s2_tb is not None:
        s2_tb = None if s2_tb == -1 else s2_tb

    enable_cache = None if not args.no_cache else False

    cfg = build_config(
        stage1_model=args.stage1_model,
        stage2_model=args.stage2_model,
        stage1_window_size=args.stage1_window,
        stage1_overlap=args.stage1_overlap,
        stage2_max_questions=args.stage2_max_questions,
        stage2_max_pages=args.stage2_max_pages,
        image_dpi=args.dpi,
        image_quality=args.image_quality,
        stage1_thinking_budget=s1_tb,
        stage2_thinking_budget=s2_tb,
        enable_context_caching=enable_cache,
        max_parallel_calls=args.parallel,
        output_dir=args.output,
        verbose=args.verbose,
    )

    try:
        output = run_pipeline(
            question_paper_path=args.questions,
            answer_pdf_path=args.pdf,
            config=cfg,
        )
        _print_summary(output)
        log_dir = cfg.get("output_dir") or "./output"
        print(f"  Full LLM I/O log: {log_dir}/pipeline.log")
        print()
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as exc:
        print(f"Pipeline error: {exc}", file=sys.stderr)
        sys.exit(2)


def _print_summary(output: dict) -> None:
    """Print a human-readable summary to stdout."""
    meta = output.get("metadata", {})
    results = output.get("results", [])

    attempted = sum(1 for r in results if r.get("is_attempted"))
    visual = sum(1 for r in results if r.get("has_visual_content"))
    avg_conf = 0.0
    attempted_results = [r for r in results if r.get("is_attempted")]
    if attempted_results:
        avg_conf = sum(r.get("confidence", 0) for r in attempted_results) / len(attempted_results)

    print()
    print("=" * 50)
    print("  VisionOCR – Extraction Summary")
    print("=" * 50)
    print(f"  Question paper : {meta.get('question_paper', '?')}")
    print(f"  Answer sheet   : {meta.get('answer_sheet', '?')}")
    print(f"  Total questions: {meta.get('total_questions', '?')}")
    print(f"  Total pages    : {meta.get('total_pages', '?')}")
    print(f"  Attempted      : {attempted}")
    print(f"  Not attempted  : {len(results) - attempted}")
    print(f"  Visual content : {visual}")
    print(f"  Avg confidence : {avg_conf:.2f}")
    print(f"  Stage 1 model  : {meta.get('stage1_model', '?')}")
    print(f"  Stage 2 model  : {meta.get('stage2_model', '?')}")

    s1_tb = meta.get("stage1_thinking_budget")
    s2_tb = meta.get("stage2_thinking_budget")
    tb_label = lambda v: "disabled" if v == 0 else ("unlimited" if v is None else str(v))
    print(f"  Thinking budget: S1={tb_label(s1_tb)}, S2={tb_label(s2_tb)}")

    token_usage = meta.get("token_usage") or {}
    s1 = (token_usage.get("stage1") or {}).get("summary") or {}
    s2 = (token_usage.get("stage2") or {}).get("summary") or {}
    if s1 or s2:
        def _fmt(x):
            return "N/A" if x is None else f"{x:,}"

        print(
            "  Token usage:\n"
            f"    Stage 1: in={_fmt(s1.get('input_tokens'))}, out={_fmt(s1.get('output_tokens'))}, "
            f"thinking={_fmt(s1.get('thinking_tokens'))}, total={_fmt(s1.get('total_tokens'))}\n"
            f"    Stage 2: in={_fmt(s2.get('input_tokens'))}, out={_fmt(s2.get('output_tokens'))}, "
            f"thinking={_fmt(s2.get('thinking_tokens'))}, total={_fmt(s2.get('total_tokens'))}"
        )
    print("=" * 50)
    print()


if __name__ == "__main__":
    main()
