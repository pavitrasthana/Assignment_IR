
from pathlib import Path
from io import BytesIO
import pandas as pd
import fitz

from docx import Document


# --------------------------------------------------
# 1. PDF EXTRACTION
# --------------------------------------------------

def extract_pdf(file_bytes):

    text = []

    pdf = fitz.open(
        stream=file_bytes,
        filetype="pdf"
    )

    try:
        for page in pdf:
            page_text = page.get_text("text")
            text.append(page_text)

    finally:
        pdf.close()

    return "\n".join(text)


# --------------------------------------------------
# 2. DOCX EXTRACTION
# --------------------------------------------------

def extract_docx(file_bytes):

    document = Document(BytesIO(file_bytes))

    text = []

    # Extract paragraphs
    for paragraph in document.paragraphs:

        if paragraph.text.strip():
            text.append(paragraph.text)

    # Extract tables
    for table in document.tables:

        for row in table.rows:

            row_text = [
                cell.text.strip()
                for cell in row.cells
            ]

            text.append(" | ".join(row_text))

    return "\n".join(text)


# --------------------------------------------------
# 3. TXT EXTRACTION
# --------------------------------------------------

def extract_txt(file_bytes):

    try:
        return file_bytes.decode("utf-8-sig")

    except UnicodeDecodeError:
        return file_bytes.decode(
            "latin-1",
            errors="replace"
        )


# --------------------------------------------------
# 4. CSV EXTRACTION
# --------------------------------------------------

def extract_csv(file_bytes):

    dataframe = pd.read_csv(
        BytesIO(file_bytes),
        dtype=str,
        keep_default_na=False
    )

    return dataframe.to_string(
        index=False
    )


# --------------------------------------------------
# 5. EXCEL EXTRACTION
# --------------------------------------------------

def extract_excel(file_bytes):

    excel_file = pd.ExcelFile(
        BytesIO(file_bytes)
    )

    extracted_text = []

    for sheet_name in excel_file.sheet_names:

        dataframe = pd.read_excel(
            excel_file,
            sheet_name=sheet_name,
            dtype=str
        )

        extracted_text.append(
            f"Sheet: {sheet_name}"
        )

        extracted_text.append(
            dataframe.fillna("").to_string(index=False)
        )

    return "\n".join(extracted_text)


# --------------------------------------------------
# 6. COMMON UPLOADED FILE EXTRACTOR
# --------------------------------------------------

def extract_uploaded_file(uploaded_file):

    filename = uploaded_file.name

    extension = Path(filename).suffix.lower()

    file_bytes = uploaded_file.getvalue()

    if extension == ".pdf":

        text = extract_pdf(file_bytes)

    elif extension == ".docx":

        text = extract_docx(file_bytes)

    elif extension == ".txt":

        text = extract_txt(file_bytes)

    elif extension == ".csv":

        text = extract_csv(file_bytes)

    elif extension in [".xlsx", ".xlsm"]:

        text = extract_excel(file_bytes)

    else:

        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    if not text.strip():

        raise ValueError(
            "No extractable text found in the document."
        )

    return text


# --------------------------------------------------
# 7. LOAD EXISTING CRANFIELD DOCUMENTS
# --------------------------------------------------

def load_cranfield_documents(
    directory="dataset/documents"
):

    documents = {}

    folder = Path(directory)

    if not folder.exists():
        # An absent optional dataset should not prevent uploaded-file mode.
        return documents

    for file_path in sorted(folder.glob("*.txt")):

        doc_id = file_path.stem

        text = file_path.read_text(
            encoding="utf-8"
        )

        documents[doc_id] = {

            "document_id": doc_id,

            "filename": file_path.name,

            "file_type": "txt",

            "source": "cranfield",

            "text": text,

            "word_count": len(text.split())
        }

    return documents
