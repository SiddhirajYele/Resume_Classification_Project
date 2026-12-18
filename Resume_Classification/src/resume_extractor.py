from pathlib import Path
from pypdf import PdfReader
from docx import Document

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

def extract_text_from_path(file_path):
    """Extract text from a PDF, DOCX, or TXT file on disk."""
    path = Path(file_path)
    ext = path.suffix.lower()

    try:
        if ext == ".pdf":
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
        if ext == ".docx":
            document = Document(str(path))
            return "\n".join(paragraph.text for paragraph in document.paragraphs).strip()
        if ext == ".txt":
            return path.read_text(encoding="utf-8", errors="ignore").strip()
    except Exception as exc:
        print(f"Could not read {path.name}: {exc}")
    return ""

def extract_text_from_upload(uploaded_file):
    """Extract text from a Streamlit uploaded file."""
    name = uploaded_file.name.lower()
    try:
        if name.endswith(".pdf"):
            reader = PdfReader(uploaded_file)
            return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
        if name.endswith(".docx"):
            document = Document(uploaded_file)
            return "\n".join(paragraph.text for paragraph in document.paragraphs).strip()
        if name.endswith(".txt"):
            return uploaded_file.getvalue().decode("utf-8", errors="ignore").strip()
    except Exception as exc:
        raise ValueError(f"Unable to read this file: {exc}") from exc
    raise ValueError("Unsupported file format. Please upload PDF, DOCX, or TXT.")
