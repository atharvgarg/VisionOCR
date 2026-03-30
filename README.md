# VisionOCR

VisionOCR is a two-stage Gemini-based pipeline for extracting student answers from scanned exam answer sheets and mapping them question-wise.

It is designed for messy, real-world sheets where answers can be:
- out of order
- spread across multiple pages
- partially unlabeled
- mixed with diagrams/graphs

## How It Works

1. **Stage 1 (Coarse Extraction)**
   - Reads page images + question paper
   - Detects attempted questions
   - Produces rough answer text and candidate page mapping

2. **Stage 2 (Refine + Validate)**
   - Re-checks Stage 1 output with focused page/question clusters
   - Cleans answer text
   - Corrects mappings and handles sub-answers / optional branches
   - Produces final structured output

## Repository Structure

- `cli.py` - command-line entrypoint
- `pipeline.py` - end-to-end orchestration
- `stage1_extract.py` - Stage 1 logic
- `stage2_refine.py` - Stage 2 logic
- `prompts/` - stage prompts and schemas
- `data/` - sample inputs
- `.env.example` - configurable defaults

## Prerequisites

- Python 3.10+
- A Gemini API key with access to selected model(s)

## Setup

```bash
python -m venv .venv
```

Windows (PowerShell):
```bash
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create local env file:

```bash
copy .env.example .env
```

Then update `.env` values (especially `GOOGLE_API_KEY`, model names, and chunking options).

## Configuration

The pipeline supports configuration via `.env` and CLI flags.

Important knobs:
- `STAGE1_MODEL`, `STAGE2_MODEL`
- `STAGE1_WINDOW_SIZE`, `STAGE1_OVERLAP`
- `STAGE2_MAX_PAGES_PER_CLUSTER`
- `MAX_PARALLEL_CALLS`
- `IMAGE_DPI`, `IMAGE_QUALITY`
- `STAGE1_THINKING_BUDGET`, `STAGE2_THINKING_BUDGET`
- `ENABLE_CONTEXT_CACHING`

See `.env.example` for the full list.

## Run

From the parent directory that contains the `VisionOCR` folder:

```bash
python -m VisionOCR.cli --questions VisionOCR/data/ews_maths_question_paper.json --pdf "VisionOCR/data/answer_sheet-merged_part3_p28-51.pdf" --output ./output
```

You can override models/chunking from CLI, for example:

```bash
python -m VisionOCR.cli --questions VisionOCR/data/ews_maths_question_paper.json --pdf "VisionOCR/data/answer_sheet-merged_part3_p28-51.pdf" --output ./output --stage1-model gemini-2.5-flash --stage2-model gemini-flash-latest --stage1-window 4 --stage1-overlap 2 --parallel 4
```

## Output

The pipeline writes a JSON result file named from the input PDF (in your output directory), including:
- extracted answers per question
- page mappings
- confidence and structured metadata
- token usage summary (stage-wise + chunk/cluster breakdown)

## Publishing This Folder as Its Own GitHub Repo

If this folder currently lives inside a larger workspace, initialize and push from inside `VisionOCR`:

```bash
git init
git add .
git commit -m "Initial VisionOCR pipeline"
git branch -M main
git remote add origin https://github.com/atharvgarg/VisionOCR.git
git push -u origin main
```

If `origin` already exists, update it with:

```bash
git remote set-url origin https://github.com/atharvgarg/VisionOCR.git
```
