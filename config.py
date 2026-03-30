"""
Configuration for the VisionOCR pipeline.

All parameters are loaded from environment variables with sensible defaults.
CLI flags can override these at runtime by passing a config dict to the pipeline.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# API Keys
# ---------------------------------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# ---------------------------------------------------------------------------
# Model selection (overridable per stage)
# ---------------------------------------------------------------------------
STAGE1_MODEL = os.getenv("VISIONOCR_STAGE1_MODEL", "gemini-3.1-flash-lite-preview")
STAGE2_MODEL = os.getenv("VISIONOCR_STAGE2_MODEL", "gemini-3.1-flash-lite-preview")

# ---------------------------------------------------------------------------
# Stage 1: Coarse extraction – sliding window over page images
# ---------------------------------------------------------------------------
STAGE1_WINDOW_SIZE = int(os.getenv("VISIONOCR_STAGE1_WINDOW_SIZE", "5"))
STAGE1_OVERLAP = int(os.getenv("VISIONOCR_STAGE1_OVERLAP", "2"))

# ---------------------------------------------------------------------------
# Stage 2: Refinement – batched per page-cluster
# ---------------------------------------------------------------------------
STAGE2_MAX_QUESTIONS = int(os.getenv("VISIONOCR_STAGE2_MAX_QUESTIONS", "4"))
STAGE2_MAX_PAGES = int(os.getenv("VISIONOCR_STAGE2_MAX_PAGES", "6"))

# ---------------------------------------------------------------------------
# Image conversion
# ---------------------------------------------------------------------------
IMAGE_DPI = int(os.getenv("VISIONOCR_IMAGE_DPI", "200"))
IMAGE_FORMAT = os.getenv("VISIONOCR_IMAGE_FORMAT", "JPEG")
IMAGE_QUALITY = int(os.getenv("VISIONOCR_IMAGE_QUALITY", "95"))

# ---------------------------------------------------------------------------
# LLM call settings
# ---------------------------------------------------------------------------
MAX_OUTPUT_TOKENS = int(os.getenv("VISIONOCR_MAX_OUTPUT_TOKENS", "65536"))
MAX_RETRIES = int(os.getenv("VISIONOCR_MAX_RETRIES", "3"))
RETRY_DELAY_SECONDS = float(os.getenv("VISIONOCR_RETRY_DELAY", "2.0"))
MAX_PARALLEL_CALLS = int(os.getenv("VISIONOCR_MAX_PARALLEL_CALLS", "4"))

# Thinking budget per stage (Gemini 2.5+ only).
# 0 = disable thinking, positive int = cap thinking tokens, -1 = unlimited.
_s1_tb = os.getenv("VISIONOCR_STAGE1_THINKING_BUDGET", "0")
STAGE1_THINKING_BUDGET: int | None = None if _s1_tb == "-1" else int(_s1_tb)
_s2_tb = os.getenv("VISIONOCR_STAGE2_THINKING_BUDGET", "2048")
STAGE2_THINKING_BUDGET: int | None = None if _s2_tb == "-1" else int(_s2_tb)

# Explicit context caching for repeated question text across Stage 1 chunks.
ENABLE_CONTEXT_CACHING = os.getenv("VISIONOCR_ENABLE_CONTEXT_CACHING", "true").lower() == "true"

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
OUTPUT_DIR = os.getenv("VISIONOCR_OUTPUT_DIR", "./output")
VERBOSE = os.getenv("VISIONOCR_VERBOSE", "false").lower() == "true"

# ---------------------------------------------------------------------------
# Language (future: add more)
# ---------------------------------------------------------------------------
LANGUAGE = os.getenv("VISIONOCR_LANGUAGE", "en")


def as_dict() -> dict:
    """Return the current configuration as a plain dict.

    Useful for logging, serialising into output metadata, and for the CLI to
    build an override dict that the pipeline accepts.
    """
    return {
        "stage1_model": STAGE1_MODEL,
        "stage2_model": STAGE2_MODEL,
        "stage1_window_size": STAGE1_WINDOW_SIZE,
        "stage1_overlap": STAGE1_OVERLAP,
        "stage2_max_questions": STAGE2_MAX_QUESTIONS,
        "stage2_max_pages": STAGE2_MAX_PAGES,
        "image_dpi": IMAGE_DPI,
        "image_format": IMAGE_FORMAT,
        "image_quality": IMAGE_QUALITY,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "max_retries": MAX_RETRIES,
        "retry_delay_seconds": RETRY_DELAY_SECONDS,
        "max_parallel_calls": MAX_PARALLEL_CALLS,
        "stage1_thinking_budget": STAGE1_THINKING_BUDGET,
        "stage2_thinking_budget": STAGE2_THINKING_BUDGET,
        "enable_context_caching": ENABLE_CONTEXT_CACHING,
        "output_dir": OUTPUT_DIR,
        "verbose": VERBOSE,
        "language": LANGUAGE,
    }


def build_config(**overrides) -> dict:
    """Return a config dict with optional overrides applied.

    The pipeline functions accept a config dict so callers (CLI, Django, tests)
    can tweak values without touching env vars.
    """
    cfg = as_dict()
    for key, value in overrides.items():
        if value is not None and key in cfg:
            cfg[key] = value
    return cfg
