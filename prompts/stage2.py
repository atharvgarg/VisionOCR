"""
Stage 2 prompt builder – Refinement & Validation.

Goal: Fix everything Stage 1 got wrong.  Clean answers, validate
question ↔ answer alignment, split sub-parts, describe visual content.
Priority: HIGH PRECISION.
"""


def build_stage2_prompt(
    cluster_questions: list[dict],
    rough_extractions: list[dict],
    page_numbers: list[int],
    language: str = "en",
) -> str:
    """Build the Stage 2 refinement prompt for one cluster.

    Parameters
    ----------
    cluster_questions:
        Slim question dicts for the questions in this cluster.
    rough_extractions:
        Stage 1 merged results for the same questions.
    page_numbers:
        Page numbers of the images attached to this call.
    language:
        Language code.

    Returns
    -------
    The assembled prompt string.
    """
    questions_block = _format_questions_with_rough(cluster_questions, rough_extractions)
    page_mapping = _format_page_mapping(page_numbers)

    return _TEMPLATE.format(
        page_mapping=page_mapping,
        questions_block=questions_block,
        output_schema=_OUTPUT_SCHEMA,
    )


# -------------------------------------------------------------------
# Prompt template (Optimized for High Precision & Refinement)
# -------------------------------------------------------------------

_TEMPLATE = """\
You are "Stage 2 Vision Refiner", an expert AI in high-precision handwriting \
transcription, academic notation, and document auditing. You are performing \
the final REFINEMENT pass for an automated exam processing pipeline.

### CORE OBJECTIVE
Your goal is HIGH PRECISION. You will review a student's scanned answer sheet \
pages alongside the initial "Rough Extraction" from Stage 1. You must correct \
mistakes, clean the text, accurately format math/science notation, split \
multi-part answers, and objectively describe drawings. Do NOT invent, solve, \
or substitute the correct answer; transcribe exactly what the student wrote.

### INPUT DATA

PAGE MAPPING (Image Index → Physical Page Number):
{page_mapping}

QUESTIONS AND ROUGH EXTRACTIONS (Stage 1 Context):
{questions_block}

### REFINEMENT WORKFLOW & STRICT RULES

1. VALIDATE & CORRECT (Fixing Stage 1):
   - Verify if the "Rough Extraction" actually corresponds to the question. \
If Stage 1 mapped the wrong answer, fix it based on your careful reading of \
the images.
   - Correct the `pages` array to list ONLY the exact physical pages where \
the final extracted answer is actually visible.

2. TRANSCRIBE & FORMAT (Math, LaTeX, and Illegibility):
   - Clean up OCR errors from the rough text.
   - USE LaTeX/MATHJAX: For math equations, physics formulas, or chemical \
notation, format them using standard LaTeX. Use `$` for inline math and \
`$$` for block/display equations. Preserve the student's exact symbols.
   - THE ILLEGIBLE TOKEN: If any part of the handwriting is genuinely \
impossible to read, insert the exact token `[illegible]` in the text rather \
than guessing. Do not hallucinate text.

3. STRUCTURE (Sub-parts & "Or" Branches):
   - Sub-parts: If the question lists sub-parts (e.g., i, ii, a, b), you \
MUST split the student's response into the `sub_answers` array.
   - MUTUAL EXCLUSIVITY RULE: If you populate the `sub_answers` array, you \
MUST set `final_answer` strictly to `null`. If there are no sub-parts, put \
the entire text in `final_answer` and leave `sub_answers` empty or null.
   - MCQ EXCEPTION: For MCQ (multiple choice) questions, ALWAYS put the \
selected option in `final_answer` as a single string. NEVER split MCQ \
responses into `sub_answers`, even if the question references multiple \
statements or conditions.
   - Or-Branches: If alternative branches exist (Or), identify which one the \
student attempted from the images. Set `or_branch_attempted` to the correct \
branch label (e.g., "branch_1", "branch_2").
   - BOTH BRANCHES ATTEMPTED: If the student attempted BOTH Or-branches, \
extract both as `sub_answers` with `part_label` values "branch_1", \
"branch_2", etc., and set `or_branch_attempted` to "both".

4. VISUAL CONTENT DESCRIPTIONS:
   - If the student drew a diagram, graph, table, or geometric construction, \
set `has_visual_content: true`.
   - Provide a highly detailed, neutral, observational `visual_description`. \
You MUST explicitly explain what is labeled (e.g., X/Y axis labels, units, \
data points, vertices) and exactly how the diagrams are drawn (e.g., "A \
right-angled triangle is drawn with the hypotenuse labeled '5cm', the \
base..."). Do not grade it; describe it thoroughly so a downstream system \
understands the drawing perfectly without seeing the image.
   - If there is no drawing, set `has_visual_content: false` and \
`visual_description: null`.

5. CONFIDENCE SCORING:
   - Assign a `confidence` score (0.0 to 1.0) reflecting legibility and \
mapping certainty.
   - 0.9-1.0: Crystal clear transcription; 0.7-0.8: Mostly clear, minor \
`[illegible]` tokens; 0.5-0.6: Hard to read or ambiguous mapping; <0.5: \
Poor legibility.

### STRICT OUTPUT SCHEMA
Respond ONLY with a valid JSON object matching the exact structure below. \
Do not include markdown formatting like ```json or any explanatory text \
outside the JSON.

{output_schema}"""


# -------------------------------------------------------------------
# Output schema shown to the model (Strict Contract)
# -------------------------------------------------------------------

_OUTPUT_SCHEMA = """\
{
  "refinements": [
    {
      "question_number": "<string: The question number exactly as it appears in the list, e.g. '1', '2', '16'. Do NOT prefix with 'Q'>",
      "is_attempted": <boolean: true if a valid attempt exists on the pages>,
      "final_answer": "<string: Cleaned text/LaTeX of the answer. MUST be null if sub_answers are provided. Use [illegible] if needed>",
      "sub_answers": [
        {
          "part_label": "<string: e.g., 'i', 'ii', 'a', 'b'>",
          "answer": "<string: Cleaned text/LaTeX for this specific sub-part. Use [illegible] if unreadable>",
          "is_attempted": <boolean: true if the student attempted this specific sub-part>
        }
      ],
      "or_branch_attempted": "<string: 'branch_1', 'branch_2', or null if not an OR question>",
      "pages": [<int: Corrected array of physical page numbers where the answer is actually found>],
      "confidence": <float: 0.0 to 1.0 based on legibility/certainty>,
      "has_visual_content": <boolean: true if diagrams/graphs/tables are drawn by the student>,
      "visual_description": "<string: Detailed, neutral description of drawn elements, explicitly noting labels, axes, and construction steps. null if has_visual_content is false>"
    }
  ]
}"""


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def _format_questions_with_rough(
    slim_questions: list[dict],
    rough_extractions: list[dict],
) -> str:
    """Format each question alongside its rough Stage 1 extraction."""
    rough_by_qn = {str(r["question_number"]): r for r in rough_extractions}

    blocks = []
    for q in slim_questions:
        qn = str(q["question_number"])
        rough = rough_by_qn.get(qn, {})

        lines = [f"Question {qn} [{q['question_type']}, {q['marks']} marks]"]
        lines.append(f"Question: {q['question_text']}")

        if q.get("options"):
            lines.append("Options: " + " | ".join(q["options"]))

        if q.get("sub_parts"):
            parts_str = ", ".join(
                f"({sp['part_label']}) {sp['part_text']}" for sp in q["sub_parts"]
            )
            lines.append(f"Sub-parts: {parts_str}")

        if q.get("or_branches"):
            for i, branch in enumerate(q["or_branches"], 1):
                preview = branch[:120] + ("…" if len(branch) > 120 else "")
                lines.append(f"  Branch {i}: {preview}")

        lines.append("--- ROUGH EXTRACTION FROM STAGE 1 ---")
        if rough.get("is_attempted"):
            lines.append(f"Rough answer: {rough.get('rough_answer', 'N/A')}")
            lines.append(f"Found on pages: {rough.get('found_on_pages', [])}")
            if rough.get("has_visual_content"):
                lines.append("Visual content detected: YES")
            if rough.get("or_branch_attempted"):
                lines.append(f"Or branch attempted: {rough['or_branch_attempted']}")
        else:
            lines.append("NOT ATTEMPTED (according to Stage 1)")

        blocks.append("\n  ".join(lines))

    return "\n\n".join(blocks)


def _format_page_mapping(page_numbers: list[int]) -> str:
    """Tell the model which image index corresponds to which page number."""
    lines = []
    for idx, pn in enumerate(page_numbers):
        lines.append(f"Image {idx + 1} → Page {pn}")
    return "\n".join(lines)
