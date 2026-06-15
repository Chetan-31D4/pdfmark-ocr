"""pdfmark-ocr: fast, fully-local PDF -> Markdown with image OCR."""

from .converter import stitch_full_pdf, main

__version__ = "0.1.2"
__all__ = ["stitch_full_pdf", "main", "__version__"]
