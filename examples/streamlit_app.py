"""
Streamlit front-end for pdfmark-ocr.

Upload a PDF or an image; get back a Markdown file and a ZIP of the parsed
images (the ZIP is empty if the document had no images). Everything runs
locally -- no API calls.

Run it:
    pip install "pdfmark-ocr[app]"
    streamlit run streamlit_app.py
"""

import os

import streamlit as st

from pdf2md_ocr import convert, IMAGE_EXTS

st.set_page_config(page_title="pdfmark-ocr", page_icon="📄")
st.title("📄 pdfmark-ocr")
st.caption("Local PDF / image → Markdown + a ZIP of parsed images. No data leaves the server.")

accepted = ["pdf"] + [e.lstrip(".") for e in sorted(IMAGE_EXTS)]
uploaded = st.file_uploader("Upload a PDF or image", type=accepted)

with st.sidebar:
    st.header("Options")
    engine = st.selectbox("OCR engine", ["rapidocr", "easyocr"], index=0)
    max_dim = st.slider("Max image dimension (px)", 500, 3000, 1500, step=100)

if uploaded is not None:
    stem = os.path.splitext(uploaded.name)[0] or "output"
    with st.spinner(f"Converting {uploaded.name} …"):
        result = convert(
            uploaded.getvalue(),
            filename=uploaded.name,
            engine=engine,
            max_dim=max_dim,
        )

    st.success(f"Done — {result.image_count} image(s) parsed.")

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "⬇️ Download Markdown",
            data=result.markdown,
            file_name=f"{stem}.md",
            mime="text/markdown",
        )
    with col2:
        st.download_button(
            "⬇️ Download images (ZIP)",
            data=result.zip_bytes,
            file_name=f"{stem}_images.zip",
            mime="application/zip",
        )

    with st.expander("Preview markdown"):
        st.markdown(result.markdown)
