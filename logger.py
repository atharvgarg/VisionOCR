"""
Centralised logging setup for VisionOCR.

Creates two handlers:
- Console: clean INFO-level progress messages
- File:    detailed DEBUG-level log with full LLM prompts and responses,
           **overwritten** on every pipeline run so the file always reflects
           the latest execution.
"""

import json
import logging
import os
from pathlib import Path


_LOG_CONFIGURED = False


def setup_logging(output_dir: str, verbose: bool = False) -> str:
    """Initialise logging for a pipeline run.

    Parameters
    ----------
    output_dir:
        Directory where the log file is written.
    verbose:
        When ``True``, console also shows DEBUG messages.

    Returns
    -------
    Absolute path to the log file.
    """
    global _LOG_CONFIGURED

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    log_path = os.path.join(output_dir, "pipeline.log")

    root = logging.getLogger()

    if _LOG_CONFIGURED:
        for handler in root.handlers[:]:
            root.removeHandler(handler)
            handler.close()

    root.setLevel(logging.DEBUG)

    fmt_console = logging.Formatter(
        "%(asctime)s │ %(message)s",
        datefmt="%H:%M:%S",
    )
    fmt_file = logging.Formatter(
        "%(asctime)s [%(levelname)-5s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG if verbose else logging.INFO)
    ch.setFormatter(fmt_console)
    root.addHandler(ch)

    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt_file)
    root.addHandler(fh)

    for noisy in ("PIL", "httpcore", "httpx", "google_genai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _LOG_CONFIGURED = True
    return log_path


def log_llm_io(
    logger: logging.Logger,
    *,
    stage: str,
    label: str,
    model: str,
    prompt: str,
    images_count: int,
    response: dict | list,
) -> None:
    """Log an LLM call's input and output.

    Console gets a compact one-liner; log file gets the full prompt and
    the pretty-printed JSON response.
    """
    prompt_lines = prompt.count("\n") + 1
    resp_json = json.dumps(response, indent=2, ensure_ascii=False)

    if isinstance(response, dict):
        shape = f"keys={list(response.keys())}"
    else:
        shape = f"list[{len(response)}]"

    logger.info(
        "[%s] %s  |  model=%s  images=%d  prompt_lines=%d  response=%s",
        stage, label, model, images_count, prompt_lines, shape,
    )

    logger.debug(
        "[%s] %s — FULL PROMPT (%d lines):\n"
        "┌─────────────────────────────────────────\n"
        "%s\n"
        "└─────────────────────────────────────────",
        stage, label, prompt_lines, prompt,
    )
    logger.debug(
        "[%s] %s — FULL RESPONSE:\n"
        "┌─────────────────────────────────────────\n"
        "%s\n"
        "└─────────────────────────────────────────",
        stage, label, resp_json,
    )
