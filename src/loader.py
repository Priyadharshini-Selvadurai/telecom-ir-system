"""Load PDF / Excel / Word / text files into a list of page-level documents."""
import io
import os
import logging
import re
from dataclasses import dataclass

logging.getLogger("pypdf").setLevel(logging.ERROR)
SUPPORTED = (".pdf", ".xlsx", ".xls", ".docx", ".txt", ".csv", ".md", ".yaml")


@dataclass
class Document:
    doc_id: int
    source: str      # file name
    part: str        # page / sheet / chunk label
    category: str    # folder name (relevant / tech-relevant / irrelevant / uploaded)
    text: str

    @property
    def title(self) -> str:
        return f"{self.source} [{self.part}]"


def _pdf(data, max_pages):
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    for i, page in enumerate(reader.pages[:max_pages], 1):
        try:
            yield f"p{i}", page.extract_text() or ""
        except Exception:
            yield f"p{i}", ""


def _xlsx(data, rows_per_chunk=25):
    from openpyxl import load_workbook
    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    for ws in wb.worksheets:
        buf, n = [], 0
        for row in ws.iter_rows(values_only=True):
            cells = [str(c) for c in row if c is not None]
            if cells:
                buf.append(" ".join(cells))
            if len(buf) == rows_per_chunk:
                n += 1
                yield f"{ws.title} rows{n}", "\n".join(buf)
                buf = []
        if buf:
            yield f"{ws.title} rows{n + 1}", "\n".join(buf)


def _docx(data, paras_per_chunk=15):
    import docx
    d = docx.Document(io.BytesIO(data))
    paras = [p.text for p in d.paragraphs if p.text.strip()]
    for t in d.tables:
        for r in t.rows:
            paras.append(" ".join(c.text for c in r.cells))
    for i in range(0, len(paras), paras_per_chunk):
        yield f"chunk{i // paras_per_chunk + 1}", "\n".join(paras[i:i + paras_per_chunk])


def _text(data, lines_per_chunk=40):
    lines = data.decode("utf-8", errors="ignore").splitlines()
    for i in range(0, len(lines), lines_per_chunk):
        yield f"chunk{i // lines_per_chunk + 1}", "\n".join(lines[i:i + lines_per_chunk])


def parse_file(name, data, max_pages=60):
    ext = os.path.splitext(name)[1].lower()
    if ext == ".pdf":
        return list(_pdf(data, max_pages))
    if ext in (".xlsx", ".xls"):
        return list(_xlsx(data))
    if ext == ".docx":
        return list(_docx(data))
    return list(_text(data))


def build_collection(files, max_pages=60):
    """files: iterable of (name, category, bytes). Empty parts are dropped."""
    docs = []
    for name, category, data in files:
        try:
            parts = parse_file(name, data, max_pages)
        except Exception:
            continue  # skip unreadable / corrupt files
        for part, text in parts:
            text = re.sub(r"[ \t]+", " ", text).strip()
            if len(text) > 30:
                docs.append(Document(len(docs), name, part, category, text))
    return docs


def read_folder(root):
    files = []
    for dirpath, _, names in os.walk(root):
        for n in sorted(names):
            if n.lower().endswith(SUPPORTED):
                cat = os.path.basename(dirpath)
                with open(os.path.join(dirpath, n), "rb") as fh:
                    files.append((n, cat, fh.read()))
    return files
