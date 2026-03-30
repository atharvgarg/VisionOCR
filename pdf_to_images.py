"""
Convert a student answer-sheet PDF into page images.

Uses PyMuPDF (fitz) for rendering.  Images are written to a temporary or
specified directory and returned as a list of page descriptors that the
rest of the pipeline consumes.
"""

import io
import tempfile
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

from VisionOCR.config import IMAGE_DPI, IMAGE_FORMAT, IMAGE_QUALITY


def convert_pdf_to_images(
    pdf_path: str,
    output_dir: str | None = None,
    dpi: int | None = None,
    image_format: str | None = None,
    image_quality: int | None = None,
) -> list[dict]:
    """Convert every page of *pdf_path* to an image file.

    Parameters
    ----------
    pdf_path:
        Path to the student answer-sheet PDF.
    output_dir:
        Directory to write images into.  A temporary directory is created
        when ``None``.
    dpi, image_format, image_quality:
        Override the global config values when provided.

    Returns
    -------
    List of dicts, one per page::

        [
            {"page_number": 1, "image_path": "/abs/path/page_1.jpg"},
            ...
        ]
    """
    dpi = dpi or IMAGE_DPI
    fmt = (image_format or IMAGE_FORMAT).upper()
    quality = image_quality or IMAGE_QUALITY
    ext = "jpg" if fmt == "JPEG" else fmt.lower()

    pdf = Path(pdf_path)
    if not pdf.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="visionocr_pages_")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf))
    pages: list[dict] = []

    try:
        for page_idx in range(doc.page_count):
            page = doc[page_idx]
            pix = page.get_pixmap(dpi=dpi)
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))

            if img.mode in ("RGBA", "LA", "P"):
                bg = Image.new("RGB", img.size, (255, 255, 255))
                if img.mode == "P":
                    img = img.convert("RGBA")
                bg.paste(img, mask=img.split()[-1] if img.mode in ("RGBA", "LA") else None)
                img = bg
            elif img.mode != "RGB":
                img = img.convert("RGB")

            page_num = page_idx + 1
            image_path = str(out / f"page_{page_num}.{ext}")
            img.save(image_path, format=fmt, quality=quality, optimize=True)

            pages.append({
                "page_number": page_num,
                "image_path": image_path,
            })
    finally:
        doc.close()

    return pages


def load_image_bytes(image_path: str) -> bytes:
    """Read an image file and return its raw bytes."""
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    return p.read_bytes()


def get_total_pages(pdf_path: str) -> int:
    """Return the page count of a PDF without converting it."""
    doc = fitz.open(str(pdf_path))
    count = doc.page_count
    doc.close()
    return count
