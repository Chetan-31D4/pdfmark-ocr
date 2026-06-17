"""pdfmark-ocr: fast, fully-local PDF / image -> Markdown with image OCR."""

from .converter import (
    convert,
    ConvertResult,
    make_zip,
    stitch_full_pdf,
    main,
    IMAGE_EXTS,
)

__version__ = "0.3.0"
__all__ = [
    "convert",
    "ConvertResult",
    "make_zip",
    "stitch_full_pdf",
    "main",
    "IMAGE_EXTS",
    "__version__",
]
