"""
Stage 1 prompt builder – Coarse Vision Extraction.

Goal: Get a first-pass understanding of the entire answer sheet.
Priority: HIGH RECALL — capture everything, even roughly.
"""


def build_stage1_prompt(
    slim_questions: list[dict],
    page_numbers: list[int],
    language: str = "en",
) -> str:
    """Build the full Stage 1 extraction prompt.

    Parameters
    ----------
    slim_questions:
        The complete slim question list (sent with every chunk so the model
        can identify any question on any page).
    page_numbers:
        Ordered list of page numbers corresponding to the images that will
        be attached.  e.g. ``[4, 5, 6, 7, 8]``.
    language:
        Language code for future multi-language support.

    Returns
    -------
    The assembled prompt string.
    """
    question_block = _format_questions(slim_questions)
    page_mapping = _format_page_mapping(page_numbers)

    return _TEMPLATE.format(
        page_mapping=page_mapping,
        question_block=question_block,
        output_schema=_OUTPUT_SCHEMA,
    )


def build_stage1_prompt_split(
    slim_questions: list[dict],
    page_numbers: list[int],
    language: str = "en",
) -> tuple[str, str]:
    """Return ``(cacheable_prefix, per_chunk_suffix)`` for context caching.

    The prefix contains the persona, question list, rules, and schema — all
    content that is identical across chunks.  The suffix contains only the
    page mapping for this specific chunk plus a short bridging instruction.
    """
    question_block = _format_questions(slim_questions)
    page_mapping = _format_page_mapping(page_numbers)

    prefix = _CACHEABLE_PREFIX.format(
        question_block=question_block,
        output_schema=_OUTPUT_SCHEMA,
    )
    suffix = _PER_CHUNK_SUFFIX.format(page_mapping=page_mapping)
    return prefix, suffix


# -------------------------------------------------------------------
# Prompt template (Optimized for High Recall & Structure)
# -------------------------------------------------------------------

_TEMPLATE = """\
You are "Stage 1 Vision Extractor", an AI specialized in high-recall \
handwriting detection and document layout analysis for an automated exam \
processing pipeline.

### CORE OBJECTIVE
Your primary goal is HIGH RECALL coarse extraction. You are given a set of \
scanned handwritten answer sheet pages (as images) and a structured list of \
exam questions. You must locate every attempted answer across the provided \
images, extract a rough transcript, and map it to the correct question and \
page numbers.

### INPUT DATA

PAGE MAPPING (Image Index → Physical Page Number):
{page_mapping}

QUESTION LIST (Questions to look for):
{question_block}

### EXTRACTION WORKFLOW & RULES
Follow these steps and constraints meticulously:

1. GLOBAL SCAN: Review all provided images. Answers can appear out of order \
and may span multiple pages.
2. EVALUATE ATTEMPTS: For every question in the QUESTION LIST, determine if \
the student has attempted it on the *visible* pages provided in this specific \
batch.
3. ROUGH TRANSCRIPTION (High Recall Bias):
   - Extract the core text the student wrote. Do not worry about perfect \
formatting or resolving complex LaTeX/math notation (just transcribe the raw \
symbols as best as possible).
   - For MCQs, extract the chosen option letter/text (e.g., "(B) 45").
   - If a question has sub-parts (i, ii, etc.), group them together into a \
single `rough_answer` string. Fine-grained splitting happens in a later stage.
4. CROSSED-OUT WORK (CRITICAL):
   - If an entire answer is heavily crossed out and no alternative attempt \
exists, skip it entirely — do NOT include it in the output.
   - If only parts of an answer are crossed out, ignore the crossed-out text \
and extract the valid remaining text.
5. "OR" BRANCHES: If the question description notes alternative branches \
(Or), determine which one the student attempted and output exactly \
"branch_1", "branch_2", etc.
6. VISUAL CONTENT: If the answer relies on a student-drawn diagram, graph, \
table, or geometric construction, set `has_visual_content: true`.
7. PAGE ATTRIBUTION: The `found_on_pages` array MUST ONLY contain integers \
explicitly listed in the PAGE MAPPING above. Do not hallucinate page numbers. \
Map the image you are looking at to its corresponding physical page number.

### CRITICAL: SPARSE OUTPUT
ONLY include questions you actually find attempted on the visible pages. \
Do NOT include unattempted questions. If a question has no answer on any \
of the visible pages, simply omit it from the output array entirely. \
The output array may be empty if no answers are found on these pages.

### STRICT OUTPUT SCHEMA
You must respond with ONLY a valid JSON object matching the exact structure \
below. Do not include markdown formatting like ```json or any explanatory \
text outside the JSON.

{output_schema}"""


# -------------------------------------------------------------------
# Output schema shown to the model (Strict Contract)
# -------------------------------------------------------------------

_OUTPUT_SCHEMA = """\
{
  "extractions": [
    {
      "question_number": "<string: The question number exactly as it appears in the QUESTION LIST, e.g. '1', '2', '16'. Do NOT prefix with 'Q'>",
      "is_attempted": true,
      "rough_answer": "<string: Coarse transcript of the answer>",
      "found_on_pages": [<int: Physical page numbers from the PAGE MAPPING where the answer appears>],
      "has_visual_content": <boolean: true if the answer includes student-drawn diagrams/graphs, else false>,
      "or_branch_attempted": "<string: 'branch_1', 'branch_2', etc., based on the order in the QUESTION LIST, or null if not applicable>"
    }
  ]
}

IMPORTANT: The "extractions" array should ONLY contain questions you found \
attempted on the visible pages. Omit all unattempted questions. The array \
can be empty [] if no answers appear on these pages."""


# -------------------------------------------------------------------
# Split templates for context caching
# -------------------------------------------------------------------

_CACHEABLE_PREFIX = """\
You are "Stage 1 Vision Extractor", an AI specialized in high-recall \
handwriting detection and document layout analysis for an automated exam \
processing pipeline.

### CORE OBJECTIVE
Your primary goal is HIGH RECALL coarse extraction. You will receive a set of \
scanned handwritten answer sheet pages (as images) and a structured list of \
exam questions. You must locate every attempted answer across the provided \
images, extract a rough transcript, and map it to the correct question and \
page numbers.

### QUESTION LIST (Questions to look for):
{question_block}

### EXTRACTION WORKFLOW & RULES
Follow these steps and constraints meticulously:

1. GLOBAL SCAN: Review all provided images. Answers can appear out of order \
and may span multiple pages.
2. EVALUATE ATTEMPTS: For every question in the QUESTION LIST, determine if \
the student has attempted it on the *visible* pages provided.
3. ROUGH TRANSCRIPTION (High Recall Bias):
   - Extract the core text the student wrote. Do not worry about perfect \
formatting or resolving complex LaTeX/math notation (just transcribe the raw \
symbols as best as possible).
   - For MCQs, extract the chosen option letter/text (e.g., "(B) 45").
   - If a question has sub-parts (i, ii, etc.), group them together into a \
single `rough_answer` string. Fine-grained splitting happens in a later stage.
4. CROSSED-OUT WORK (CRITICAL):
   - If an entire answer is heavily crossed out and no alternative attempt \
exists, skip it entirely — do NOT include it in the output.
   - If only parts of an answer are crossed out, ignore the crossed-out text \
and extract the valid remaining text.
5. "OR" BRANCHES: If the question description notes alternative branches \
(Or), determine which one the student attempted and output exactly \
"branch_1", "branch_2", etc.
6. VISUAL CONTENT: If the answer relies on a student-drawn diagram, graph, \
table, or geometric construction, set `has_visual_content: true`.
7. PAGE ATTRIBUTION: The `found_on_pages` array MUST ONLY contain integers \
explicitly listed in the PAGE MAPPING that will follow. Do not hallucinate \
page numbers. Map the image you are looking at to its corresponding physical \
page number.

### CRITICAL: SPARSE OUTPUT
ONLY include questions you actually find attempted on the visible pages. \
Do NOT include unattempted questions. If a question has no answer on any \
of the visible pages, simply omit it from the output array entirely. \
The output array may be empty if no answers are found on these pages.

### STRICT OUTPUT SCHEMA
You must respond with ONLY a valid JSON object matching the exact structure \
below. Do not include markdown formatting like ```json or any explanatory \
text outside the JSON.

{output_schema}"""


_PER_CHUNK_SUFFIX = """\
PAGE MAPPING (Image Index → Physical Page Number):
{page_mapping}

The images attached to this message correspond to the pages listed above. \
Analyze them now following the instructions and question list provided \
earlier."""


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def _format_questions(slim_questions: list[dict]) -> str:
    """Format the slim question list into a readable block for the prompt."""
    lines = []
    for q in slim_questions:
        qn = q['question_number']
        parts = [f"Question {qn} [{q['question_type']}, {q['marks']} marks]"]
        parts.append(q["question_text"])

        if q.get("options"):
            parts.append("Options: " + " | ".join(q["options"]))

        if q.get("sub_parts"):
            sub_labels = [sp["part_label"] for sp in q["sub_parts"]]
            parts.append(f"Sub-parts: ({'), ('.join(sub_labels)})")

        if q.get("or_branches"):
            parts.append(
                f"NOTE: This question has {len(q['or_branches'])} alternative "
                f"branches (Or). The student attempts only one."
            )

        lines.append("\n  ".join(parts))

    return "\n\n".join(lines)


def _format_page_mapping(page_numbers: list[int]) -> str:
    """Tell the model which image index corresponds to which page number."""
    lines = []
    for idx, pn in enumerate(page_numbers):
        lines.append(f"Image {idx + 1} → Page {pn}")
    return "\n".join(lines)
