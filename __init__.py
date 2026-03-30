"""
VisionOCR - Format-agnostic answer extraction pipeline.

Two-stage LLM pipeline where Stage 1 broadly extracts answers and page mappings
from student answer sheets, and Stage 2 refines, validates, and corrects them
using focused context and batching.
"""

__version__ = "0.1.0"
