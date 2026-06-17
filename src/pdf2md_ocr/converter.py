"""
pdf2md_ocr.converter  --  Fast, fully-local PDF / image -> Markdown

Native text is read directly from the PDF (instant). Only embedded IMAGES are
sent to OCR. Standalone image files (.png/.jpg/...) are OCR'd directly. Speed
comes from:

  1. Engine choice at runtime:  --engine rapidocr  (ONNX, fastest on CPU)
                                --engine easyocr   (optional, pip install pdfmark-ocr[easyocr])
  2. Parallel page processing across CPU cores (one OCR engine per worker).
  3. A per-worker image cache so repeated logos/headers are OCR'd only once.
  4. Image downscaling + thread tuning + EasyOCR canvas/quantization.

Every conversion yields two things:
  * markdown  -- the extracted text + image OCR, stitched together
  * images    -- the parsed images, bundled into a downloadable ZIP

Everything runs locally. No API calls, no data leaves the machine.

Programmatic use (e.g. a Streamlit upload handler):

    from pdf2md_ocr import convert
    result = convert(uploaded_bytes, filename="report.pdf")
    st.download_button("Markdown", result.markdown, file_name="report.md")
    st.download_button("Images (zip)", result.zip_bytes, file_name="report_images.zip")
"""

import os
import io
import ssl
import time
import zipfile
import hashlib
import argparse
import tempfile
from dataclasses import dataclass
from multiprocessing import Pool

# --- PROXY / SSL OVERRIDE ---
try:
    if not os.environ.get('PYTHONHTTPSVERIFY', '') and getattr(ssl, '_create_unverified_context', None):
        ssl._create_default_https_context = ssl._create_unverified_context
except Exception:
    pass
# ----------------------------

# Image file extensions we accept as direct input (anything Pillow can open).
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".tif", ".tiff",
              ".bmp", ".webp", ".gif", ".ppm", ".pgm"}

# ============================================================================
# OCR ENGINE ABSTRACTION
# Both engines take PNG bytes and return a list[str] of text lines, so the rest
# of the pipeline doesn't care which one is used.
# ============================================================================

def build_engine(name, threads):
    """Create an OCR engine. Called once per process (heavy)."""
    if name == "rapidocr":
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as e:
            raise SystemExit(
                "rapidocr is not installed. Run:  pip install pdfmark-ocr"
            ) from e
        try:
            eng = RapidOCR(intra_op_num_threads=threads, inter_op_num_threads=1)
        except TypeError:                      # older rapidocr without these kwargs
            eng = RapidOCR()
        return ("rapidocr", eng)

    if name == "easyocr":
        try:
            import torch
            import easyocr
        except ImportError as e:
            raise SystemExit(
                "easyocr is not installed. Run:  pip install \"pdfmark-ocr[easyocr]\""
            ) from e
        torch.set_num_threads(max(1, threads))
        # quantize=True -> int8 CPU inference (faster). verbose=False -> quiet.
        reader = easyocr.Reader(['en'], gpu=False, quantize=True,
                                verbose=False, download_enabled=True)
        return ("easyocr", reader)

    raise ValueError(f"unknown engine: {name}")


def run_ocr(engine, img_bytes, max_dim):
    """Run OCR on PNG bytes, return list[str] of detected lines."""
    name, eng = engine
    if name == "rapidocr":
        result, _ = eng(img_bytes)
        return [line[1] for line in result] if result else []
    # easyocr -- cap canvas at our downscale size so it doesn't re-upscale
    return eng.readtext(img_bytes, detail=0, canvas_size=max_dim, mag_ratio=1.0)


def _downscale_for_ocr(img_bytes, max_dim):
    """Normalise image bytes for OCR: RGB/grayscale, within max_dim.

    Returns the original bytes untouched when nothing needs changing (fast path
    for ordinary screenshots/photos). Odd colour spaces (CMYK, palette, RGBA
    that PDFs hand back) are converted so the OCR engine doesn't choke on them.
    """
    from PIL import Image
    img = Image.open(io.BytesIO(img_bytes))
    too_big = img.width > max_dim or img.height > max_dim
    odd_mode = img.mode not in ("RGB", "L")
    if not (too_big or odd_mode):
        return img_bytes
    if odd_mode:
        img = img.convert("RGB")
    if too_big:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ============================================================================
# PER-PAGE WORKER
# Each worker process opens the PDF once and keeps its own engine + image cache.
# ============================================================================

_W = {}  # per-process state: engine, doc, config, cache


# A page with fewer native-text characters than this is treated as
# "text-poor" (vector-drawn or scanned) and OCR'd by rendering the whole page.
PAGE_OCR_TEXT_THRESHOLD = 30


def _init_worker(pdf_path, engine_name, threads, max_dim, min_image,
                 render_dpi=200, page_ocr="auto"):
    # Limit BLAS/OMP threads BEFORE the engine builds its thread pools, so N
    # workers x threads doesn't oversubscribe the CPU.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(max(1, threads))
    import fitz
    _W["engine"] = build_engine(engine_name, threads)
    _W["doc"] = fitz.open(pdf_path)
    _W["max_dim"] = max_dim
    _W["min_image"] = min_image
    _W["render_dpi"] = render_dpi
    _W["page_ocr"] = page_ocr        # "auto" | "always" | "never"
    _W["cache"] = {}            # md5(img_bytes) -> ocr text (skip duplicates)


def _ocr_image_bytes(img_bytes):
    """OCR raw image bytes (downscale + dedup cache). Returns a markdown str."""
    key = hashlib.md5(img_bytes).digest()
    if key in _W["cache"]:                      # same image seen before
        ocr_text = _W["cache"][key]
    else:
        max_dim = _W["max_dim"]
        try:
            ocr_text = "\n".join(
                run_ocr(_W["engine"], _downscale_for_ocr(img_bytes, max_dim), max_dim)
            ).strip()
        except Exception as e:
            return f"> **[Error processing image]** ({e})"
        _W["cache"][key] = ocr_text

    if ocr_text:
        body = ocr_text.replace("\n", "\n> ")
        return f"> **[Extracted from Image]**\n> {body}"
    return "> **[Image contained no readable text]**"


def _ocr_page_render(page):
    """Render a whole page to a bitmap and OCR it. For pages whose text is
    vector-drawn or scanned (no extractable native text). Returns plain
    markdown text (the page's content), not a blockquote."""
    try:
        pix = page.get_pixmap(dpi=_W["render_dpi"])
        png = pix.tobytes("png")
        text = "\n".join(
            run_ocr(_W["engine"], _downscale_for_ocr(png, _W["max_dim"]), _W["max_dim"])
        ).strip()
    except Exception as e:
        return f"> **[Error OCR'ing page]** ({e})"
    return text if text else "> **[No readable text on page]**"


def _page_images(page):
    """Yield (y_position, ext, raw_bytes) for every embedded image on a page.

    Uses page.get_images()/extract_image() rather than get_text('dict') image
    blocks: the latter misses many images and -- worse -- the count varies with
    the installed PyMuPDF/MuPDF version. get_images() is stable and complete.
    """
    doc = _W["doc"]
    min_image = _W["min_image"]
    seen_xref = set()
    for info in page.get_images(full=True):
        xref = info[0]
        if xref in seen_xref:                   # same image referenced twice
            continue
        seen_xref.add(xref)
        if info[2] < min_image or info[3] < min_image:   # width/height
            continue
        try:
            extracted = doc.extract_image(xref)
        except Exception:
            continue
        if not extracted or not extracted.get("image"):
            continue
        # Vertical position of its first placement, for reading order.
        try:
            rects = page.get_image_rects(xref)
            y = rects[0].y0 if rects else float("inf")
        except Exception:
            y = float("inf")
        yield y, (extracted.get("ext") or "png"), extracted["image"]


def _process_page(page_num):
    """Build markdown for one page.

    Returns (page_num, markdown, images) where images is a list of
    (ext, raw_bytes) for every image we actually parsed on the page.
    """
    page = _W["doc"][page_num]
    images = []
    items = []   # (y_position, markdown_chunk)
    native_chars = 0

    # Native text blocks, keyed by their vertical position.
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        text = ""
        for line in block["lines"]:
            for span in line["spans"]:
                text += span["text"] + " "
            text += "\n"
        text = text.strip()
        if text:
            items.append((block["bbox"][1], text))
            native_chars += len(text)

    # Decide whether the page's text needs full-page-render OCR (vector/scanned).
    use_page_ocr = (_W["page_ocr"] == "always" or
                    (_W["page_ocr"] == "auto" and native_chars < PAGE_OCR_TEXT_THRESHOLD))

    # Embedded raster images always go into the ZIP (the document's real images).
    page_imgs = list(_page_images(page))
    for y, ext, img_bytes in page_imgs:
        images.append((ext, img_bytes))

    if use_page_ocr:
        # Text is vector-drawn or scanned: OCR the rendered page. (Embedded
        # images are part of that render, so we don't OCR them separately.)
        items.append((float("inf"), _ocr_page_render(page)))
    else:
        # Normal text path: native text + OCR of each embedded image in place.
        for y, ext, img_bytes in page_imgs:
            items.append((y, _ocr_image_bytes(img_bytes)))

    items.sort(key=lambda it: it[0])            # top-to-bottom reading order
    parts = [f"\n## Page {page_num + 1}\n"]
    parts.extend(chunk for _, chunk in items)
    parts.append("\n---\n")
    return page_num, "\n\n".join(parts), images


# ============================================================================
# RESULT + ZIP HELPERS
# ============================================================================

def _safe_ext(ext):
    ext = "".join(c for c in (ext or "") if c.isalnum()).lower()
    return ext or "png"


def make_zip(images):
    """Bundle parsed images into a ZIP archive (in memory).

    images: list of (filename, bytes).
    Returns the raw bytes of the archive. With no images, returns a valid
    *empty* ZIP -- so callers always get a downloadable file.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in images:
            zf.writestr(name, data)
    return buf.getvalue()


@dataclass
class ConvertResult:
    """The output of a conversion.

    markdown    -- the stitched markdown text
    images      -- list of (filename, bytes) for every parsed image
    source_name -- original file name (used to derive output names)
    """
    markdown: str
    images: list
    source_name: str = ""

    @property
    def zip_bytes(self):
        """The parsed images as a downloadable ZIP (empty ZIP if none)."""
        return make_zip(self.images)

    @property
    def image_count(self):
        return len(self.images)

    def save(self, out_dir=".", md_name=None, zip_name=None):
        """Write the markdown and the image ZIP to disk. Returns their paths."""
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(self.source_name or "output"))[0] or "output"
        md_path = os.path.join(out_dir, md_name or f"{stem}.md")
        zip_path = os.path.join(out_dir, zip_name or f"{stem}_images.zip")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(self.markdown)
        with open(zip_path, "wb") as f:
            f.write(self.zip_bytes)
        return md_path, zip_path


def _collect_images(results):
    """Flatten + dedupe parsed images from per-page results into named files."""
    images, seen = [], set()
    for page_num, _md, page_imgs in results:
        for i, (ext, data) in enumerate(page_imgs):
            h = hashlib.md5(data).digest()
            if h in seen:                       # same logo/header on many pages
                continue
            seen.add(h)
            images.append((f"p{page_num + 1}_img{i + 1}.{_safe_ext(ext)}", data))
    return images


# ============================================================================
# PDF PIPELINE
# ============================================================================

def _process_pdf(pdf_path, engine="rapidocr", workers=None,
                 max_dim=1500, min_image=16, verbose=True,
                 render_dpi=200, page_ocr="auto"):
    """Core PDF -> (markdown, images) conversion. Does not write any files."""
    import fitz
    total_start = time.perf_counter()

    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    doc.close()

    cpu = os.cpu_count() or 4
    if workers is None:
        workers = min(cpu, total_pages)
    workers = max(1, min(workers, total_pages or 1))
    threads = max(1, cpu // workers)            # split cores across workers

    if verbose:
        print(f"--- ENGINE: {engine} | pages: {total_pages} | page_ocr: {page_ocr} "
              f"| workers: {workers} x {threads} threads ---")

    header = f"# Full Extraction: {os.path.basename(pdf_path)}\n"
    results = []
    init_args = (pdf_path, engine, threads, max_dim, min_image, render_dpi, page_ocr)

    if workers == 1:
        # Sequential: avoid process-spawn overhead for small PDFs.
        _init_worker(*init_args)
        if verbose:
            print("[init] engine ready")
        try:
            for pn in range(total_pages):
                ps = time.perf_counter()
                results.append(_process_page(pn))
                if verbose:
                    print(f"  page {pn + 1}/{total_pages} done "
                          f"[{time.perf_counter() - ps:.2f}s, {len(results[-1][2])} imgs]")
        finally:
            doc_obj = _W.pop("doc", None)       # release the file handle (Windows)
            if doc_obj is not None:
                doc_obj.close()
    else:
        with Pool(workers, initializer=_init_worker, initargs=init_args) as pool:
            for pn, md, imgs in pool.imap_unordered(_process_page,
                                                    range(total_pages)):
                results.append((pn, md, imgs))
                if verbose:
                    print(f"  page {pn + 1}/{total_pages} done [{len(imgs)} imgs] "
                          f"({len(results)}/{total_pages})")

    results.sort(key=lambda r: r[0])            # restore page order
    final_md = header + "\n\n".join(r[1] for r in results)
    images = _collect_images(results)

    if verbose:
        elapsed = time.perf_counter() - total_start
        print(f"Pages: {total_pages} | Images parsed: {len(images)} | "
              f"TOTAL: {elapsed:.2f}s ({elapsed / max(1, total_pages):.2f}s/page)")

    return final_md, images


def stitch_full_pdf(pdf_path, output_name="full_stitched_output.md",
                    engine="rapidocr", workers=None, max_dim=1500,
                    min_image=16, zip_name=None, render_dpi=200, page_ocr="auto"):
    """Convert a PDF and write the markdown (and optionally an image ZIP).

    Kept for backwards compatibility. Returns (markdown, images).
    """
    if not os.path.exists(pdf_path):
        print(f"Error: Cannot find '{pdf_path}'")
        return None, []

    md, images = _process_pdf(pdf_path, engine, workers, max_dim, min_image,
                              render_dpi=render_dpi, page_ocr=page_ocr)

    with open(output_name, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"\nSaved -> {output_name}")

    if zip_name:
        with open(zip_name, "wb") as f:
            f.write(make_zip(images))
        print(f"Saved -> {zip_name} ({len(images)} images)")

    return md, images


# ============================================================================
# IMAGE-FILE PIPELINE
# ============================================================================

def _process_image_bytes(data, name, engine="rapidocr", max_dim=1500, verbose=True):
    """OCR a standalone image file -> (markdown, images)."""
    from PIL import Image

    total_start = time.perf_counter()
    base = os.path.basename(name) or "image"
    try:
        Image.open(io.BytesIO(data)).verify()   # validate it's a real image
    except Exception as e:
        raise ValueError(f"'{base}' is not a readable image: {e}")

    if verbose:
        print(f"--- ENGINE: {engine} | image: {base} ---")

    cpu = os.cpu_count() or 4
    engine_obj = build_engine(engine, max(1, cpu))
    try:
        text = "\n".join(
            run_ocr(engine_obj, _downscale_for_ocr(data, max_dim), max_dim)
        ).strip()
    except Exception as e:
        text = ""
        if verbose:
            print(f"  [warn] OCR failed: {e}")

    md_parts = [f"# {base}\n"]
    md_parts.append(text if text else "> **[Image contained no readable text]**")
    markdown = "\n\n".join(md_parts)

    stem = os.path.splitext(base)[0] or "image"
    ext = _safe_ext(os.path.splitext(base)[1].lstrip(".") or _sniff_ext(data).lstrip("."))
    images = [(f"{stem}.{ext}", data)]

    if verbose:
        print(f"Images parsed: 1 | TOTAL: {time.perf_counter() - total_start:.2f}s")
    return markdown, images


# ============================================================================
# UNIFIED ENTRY POINT
# ============================================================================

def _sniff_ext(data):
    """Best-effort file-type sniff from magic bytes. Returns '.ext' or ''."""
    if data[:5] == b"%PDF-":
        return ".pdf"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if data[:2] == b"BM":
        return ".bmp"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:2] in (b"II*\x00"[:2], b"MM\x00*"[:2]):
        return ".tiff"
    return ""


def convert(source, filename=None, *, engine="rapidocr", workers=None,
            max_dim=1500, min_image=16, verbose=False,
            render_dpi=200, page_ocr="auto"):
    """Convert a PDF or image into markdown + a ZIP of parsed images.

    source    -- a path (str) OR raw bytes (e.g. a Streamlit upload).
    filename  -- original name; required to detect type when source is bytes
                 without a recognisable signature.
    page_ocr  -- "auto" (default): render+OCR pages with no extractable native
                 text (vector-drawn / scanned); "always": always render+OCR
                 every page; "never": only use native text + embedded images.
    render_dpi-- resolution for full-page render OCR.

    Returns a ConvertResult with .markdown, .images, .zip_bytes.
    """
    name = filename or (source if isinstance(source, str) else "document")
    ext = os.path.splitext(name)[1].lower()

    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
        if ext not in IMAGE_EXTS and ext != ".pdf":
            ext = _sniff_ext(data)              # unknown name -> sniff content
        if ext in IMAGE_EXTS:
            md, images = _process_image_bytes(data, name, engine, max_dim, verbose)
        else:                                   # treat as PDF (default)
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
                tf.write(data)
                tmp = tf.name
            try:
                md, images = _process_pdf(tmp, engine, workers, max_dim,
                                          min_image, verbose, render_dpi, page_ocr)
            finally:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass                        # best-effort temp cleanup
    else:                                       # path on disk
        if not os.path.exists(source):
            raise FileNotFoundError(f"Cannot find '{source}'")
        if ext in IMAGE_EXTS:
            with open(source, "rb") as f:
                data = f.read()
            md, images = _process_image_bytes(data, name, engine, max_dim, verbose)
        else:
            md, images = _process_pdf(source, engine, workers, max_dim,
                                      min_image, verbose, render_dpi, page_ocr)

    return ConvertResult(md, images, source_name=os.path.basename(name))


# ============================================================================
# CLI
# ============================================================================

def main():
    p = argparse.ArgumentParser(
        prog="pdf2md",
        description="Fast local PDF/image -> Markdown (native text + image OCR). "
                    "Runs fully offline. Also writes a ZIP of parsed images.",
    )
    p.add_argument("input", help="input file: PDF or image (.png, .jpg, .tiff, ...)")
    p.add_argument("-o", "--output", default="full_stitched_output.md",
                   help="output markdown file (default: full_stitched_output.md)")
    p.add_argument("--zip", dest="zip_name", default=None,
                   help="image ZIP path (default: <output>_images.zip)")
    p.add_argument("--no-zip", action="store_true",
                   help="do not write the image ZIP")
    p.add_argument("--engine", choices=["rapidocr", "easyocr"], default="rapidocr",
                   help="OCR engine (default: rapidocr; easyocr needs the [easyocr] extra)")
    p.add_argument("--workers", type=int, default=None,
                   help="parallel page workers for PDFs (default: auto)")
    p.add_argument("--max-dim", type=int, default=1500,
                   help="downscale images larger than this (px)")
    p.add_argument("--min-image", type=int, default=16,
                   help="skip embedded images smaller than this (px); use 0 to keep all")
    p.add_argument("--page-ocr", choices=["auto", "always", "never"], default="auto",
                   help="render+OCR whole pages for vector-drawn/scanned text "
                        "(auto: only text-poor pages; default: auto)")
    p.add_argument("--render-dpi", type=int, default=200,
                   help="resolution for full-page render OCR (default: 200)")
    args = p.parse_args()

    result = convert(args.input, engine=args.engine, workers=args.workers,
                     max_dim=args.max_dim, min_image=args.min_image, verbose=True,
                     render_dpi=args.render_dpi, page_ocr=args.page_ocr)

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(result.markdown)
    print(f"\nSaved -> {args.output}")

    if not args.no_zip:
        zip_path = args.zip_name or (os.path.splitext(args.output)[0] + "_images.zip")
        with open(zip_path, "wb") as f:
            f.write(result.zip_bytes)
        print(f"Saved -> {zip_path} ({result.image_count} images)")


if __name__ == "__main__":      # required for multiprocessing on Windows
    main()
