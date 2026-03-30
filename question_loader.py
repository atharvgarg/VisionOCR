"""
Load a question paper JSON and transform it into the slim format
consumed by the extraction prompts.

Responsibilities:
- Strip internal metadata (UUIDs, correct answers, difficulty, etc.)
- Flatten MCQ options to readable strings
- Detect sub-parts inside question_text  ((i), (ii) … / i., ii. … / (a), (b) …)
- Detect "Or" branches
- Flag questions that carry embedded images
"""

import json
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Regex patterns for sub-part detection
# ---------------------------------------------------------------------------
# Matches (i), (ii), … (iv) and also (a), (b), … (d) style labels
_ROMAN_PAREN = re.compile(
    r"\((?P<label>[ivxlcdm]+|[a-h])\)\s*",
    re.IGNORECASE,
)
# Matches i., ii., iii. and a., b., c. style labels
_ROMAN_DOT = re.compile(
    r"(?:^|\n)\s*(?P<label>[ivxlcdm]+|[a-h])\.\s+",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Regex for "Or" branch detection
# ---------------------------------------------------------------------------
_OR_SPLIT = re.compile(r"\n\s*(?:Or|OR)\s*[,.]?\s*\n", re.IGNORECASE)


# ===================================================================
# Public API
# ===================================================================

def load_questions(json_path: str) -> list[dict]:
    """Load the full question paper JSON from disk."""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"Question paper not found: {json_path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_slim_questions(raw_questions: list[dict]) -> list[dict]:
    """Transform the full question list into the slim format for prompts.

    Each slim question contains only the fields the LLM needs to perform
    extraction.  Everything else (UUIDs, correct answers, chapter info,
    difficulty) is stripped.
    """
    slim = []
    for q in raw_questions:
        entry: dict = {
            "question_number": q["question_number"],
            "question_type": q.get("question_type", "UNKNOWN"),
            "marks": q.get("marks", 0),
            "question_text": q.get("question_text", ""),
            "options": _flatten_options(q.get("options")),
            "sub_parts": detect_sub_parts(q.get("question_text", "")),
            "or_branches": detect_or_branches(q.get("question_text", "")),
            "has_question_image": _has_images(q),
        }
        slim.append(entry)
    return slim


def load_question_images(
    raw_questions: list[dict],
    base_path: str | None = None,
) -> dict[str, list[str]]:
    """Collect question-image paths/URLs keyed by question_number.

    Returns a dict like ``{"30": ["path/to/fig.png"], "38": [...]}``
    Only questions that actually reference images are included.
    """
    images: dict[str, list[str]] = {}
    for q in raw_questions:
        img_list = q.get("question_image") or []
        if not img_list:
            continue
        resolved = []
        for img in img_list:
            if base_path and not img.startswith(("http://", "https://")):
                resolved.append(str(Path(base_path) / img))
            else:
                resolved.append(img)
        images[q["question_number"]] = resolved
    return images


# ===================================================================
# Sub-part & branch detection
# ===================================================================

def detect_sub_parts(question_text: str) -> list[dict] | None:
    """Parse question_text for sub-part patterns.

    Looks for patterns like:
      (i) … (ii) … (iii) …
      i. … ii. … iii. …
      (a) … (b) … (c) …

    Returns a list of ``{"part_label": "i", "part_text": "..."}`` or
    ``None`` if no sub-parts are found.
    """
    if not question_text:
        return None

    parts = _try_split(question_text, _ROMAN_PAREN)
    if parts and len(parts) >= 2:
        return parts

    parts = _try_split(question_text, _ROMAN_DOT)
    if parts and len(parts) >= 2:
        return parts

    return None


def detect_or_branches(question_text: str) -> list[str] | None:
    """Detect 'Or' / 'OR' patterns that split a question into branches.

    Returns a list of branch texts (usually 2) or ``None``.
    """
    if not question_text:
        return None

    branches = _OR_SPLIT.split(question_text)
    if len(branches) >= 2:
        return [b.strip() for b in branches if b.strip()]
    return None


# ===================================================================
# Internal helpers
# ===================================================================

def _flatten_options(options: list[dict] | None) -> list[str] | None:
    """Flatten MCQ option dicts to readable strings like ``"(A) 11"``."""
    if not options:
        return None
    flat = []
    for opt in options:
        prefix = opt.get("option_prefix", "")
        text = opt.get("option_text", "")
        flat.append(f"{prefix} {text}".strip())
    return flat


def _has_images(question: dict) -> bool:
    """Return True if the question references any images."""
    for field in ("question_image", "correct_answer_image"):
        imgs = question.get(field)
        if imgs and len(imgs) > 0:
            return True
    option_imgs = question.get("options") or []
    for opt in option_imgs:
        if isinstance(opt, dict) and opt.get("option_image"):
            return True
    return False


def _try_split(text: str, pattern: re.Pattern) -> list[dict] | None:
    """Attempt to split *text* using *pattern* into labelled parts.

    Returns a list of ``{"part_label": ..., "part_text": ...}`` if at
    least two parts are found, otherwise ``None``.
    """
    matches = list(pattern.finditer(text))
    if len(matches) < 2:
        return None

    parts = []
    for i, m in enumerate(matches):
        label = m.group("label").lower()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        part_text = text[start:end].strip()
        parts.append({"part_label": label, "part_text": part_text})

    return parts if len(parts) >= 2 else None
