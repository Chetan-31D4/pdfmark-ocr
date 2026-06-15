# Publishing `pdfmark-ocr` to PyPI

Everything is already packaged and built. The wheel + sdist are in `dist/`.
You only need to do the account/upload steps once.

## 1. One-time setup

1. **Create a PyPI account:** https://pypi.org/account/register/
   (and verify your email).
2. **Create an API token:** https://pypi.org/manage/account/token/
   - Scope: "Entire account" is fine for the first upload.
   - Copy the token — it starts with `pypi-...` and is shown only once.
3. **Install the uploader:**
   ```bash
   pip install twine
   ```

## 2. (Recommended) Test on TestPyPI first

TestPyPI is a sandbox so you don't burn a name or publish a mistake.

1. Register at https://test.pypi.org/account/register/ and make a token there.
2. Upload:
   ```bash
   twine upload --repository testpypi dist/*
   ```
   Username: `__token__`   Password: your TestPyPI token.
3. Try installing it:
   ```bash
   pip install --index-url https://test.pypi.org/simple/ \
     --extra-index-url https://pypi.org/simple/ pdfmark-ocr
   ```

## 3. Publish for real

```bash
twine upload dist/*
```

- Username: `__token__`
- Password: your PyPI token (the whole `pypi-...` string).

Within a minute anyone on Windows / macOS / Linux can run:

```bash
pip install pdfmark-ocr
pdf2md somefile.pdf
```

## Releasing a new version later

1. Bump the version in **two** places: `pyproject.toml` and
   `src/pdf2md_ocr/__init__.py` (e.g. `0.1.0` -> `0.1.1`).
   PyPI refuses to overwrite an existing version.
2. Rebuild and upload:
   ```bash
   rm -rf dist build src/*.egg-info
   python -m build
   twine upload dist/*
   ```

## Notes

- **Name availability:** if `twine upload` fails with "name already in use",
  pick a new `name` in `pyproject.toml` (the install name) and rebuild. The
  command name (`pdf2md`) and import name (`pdf2md_ocr`) can stay the same.
- **URLs** in `pyproject.toml` (`Homepage` / `Issues`) point to
  `https://github.com/Chetan-31D4/pdfmark-ocr` — update them if the repo moves.
