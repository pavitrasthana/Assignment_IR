
import json
import hashlib
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

STORAGE_DIR = BASE_DIR / "storage"
UPLOAD_DIR = STORAGE_DIR / "uploads"
TEXT_DIR = STORAGE_DIR / "extracted_text"
METADATA_FILE = STORAGE_DIR / "documents.json"


def initialize_storage():
    """Create storage directories and initialize metadata safely."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_DIR.mkdir(parents=True, exist_ok=True)

    if not METADATA_FILE.exists():
        METADATA_FILE.write_text("[]", encoding="utf-8")
        return

    try:
        content = METADATA_FILE.read_text(encoding="utf-8").strip()

        if not content:
            raise json.JSONDecodeError(
                "Metadata file is empty", content, 0
            )

        data = json.loads(content)

        if not isinstance(data, list):
            raise ValueError("Metadata must contain a JSON list.")

    except (json.JSONDecodeError, ValueError):
        # Preserve the damaged metadata before recreating it.
        backup_file = STORAGE_DIR / "documents_corrupted_backup.json"

        if not backup_file.exists():
            backup_file.write_text(
                METADATA_FILE.read_text(encoding="utf-8"),
                encoding="utf-8"
            )

        METADATA_FILE.write_text("[]", encoding="utf-8")


def load_document_metadata():
    """Load document metadata, recovering safely if necessary."""
    initialize_storage()

    try:
        with open(METADATA_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        return data if isinstance(data, list) else []

    except (json.JSONDecodeError, OSError):
        METADATA_FILE.write_text("[]", encoding="utf-8")
        return []


def save_document_metadata(metadata):
    """Save metadata atomically."""
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    temporary_file = STORAGE_DIR / "documents.tmp"

    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    temporary_file.replace(METADATA_FILE)


def save_document(uploaded_file, extracted_text):
    """
    Save the original uploaded file and its extracted text.
    Returns: (document_id, status)
    """
    file_bytes = uploaded_file.getvalue()
    filename = Path(uploaded_file.name).name
    extension = Path(filename).suffix.lower()

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    if not extracted_text or not extracted_text.strip():
        raise ValueError(
            "No text could be extracted from this document."
        )

    file_hash = hashlib.sha256(file_bytes).hexdigest()
    metadata = load_document_metadata()

    # Check for duplicates using file content.
    for record in metadata:
        if record.get("file_hash") == file_hash:
            return record["document_id"], "duplicate"

    document_id = f"UPLOAD_{uuid.uuid4().hex[:12]}"

    original_path = UPLOAD_DIR / f"{document_id}{extension}"
    extracted_path = TEXT_DIR / f"{document_id}.txt"

    # Save original file and extracted text.
    original_path.write_bytes(file_bytes)
    extracted_path.write_text(extracted_text, encoding="utf-8")

    record = {
        "document_id": document_id,
        "filename": filename,
        "file_type": extension.replace(".", ""),
        "source": "uploaded",
        "original_file": str(
            original_path.relative_to(BASE_DIR)
        ).replace("\\", "/"),
        "extracted_file": str(
            extracted_path.relative_to(BASE_DIR)
        ).replace("\\", "/"),
        "file_hash": file_hash,
        "word_count": len(extracted_text.split())
    }

    metadata.append(record)

    try:
        save_document_metadata(metadata)
    except Exception:
        # Avoid leaving incomplete files if metadata saving fails.
        original_path.unlink(missing_ok=True)
        extracted_path.unlink(missing_ok=True)
        raise

    return document_id, "saved"


def load_stored_documents():
    """Load uploaded documents from persistent storage."""
    metadata = load_document_metadata()
    documents = {}

    for record in metadata:
        relative_path = record.get("extracted_file")
        document_id = record.get("document_id")
        if not relative_path or not document_id:
            continue
        extracted_path = (BASE_DIR / relative_path).resolve()
        if BASE_DIR.resolve() not in extracted_path.parents:
            continue

        if not extracted_path.exists():
            continue

        try:
            text = extracted_path.read_text(encoding="utf-8")
        except OSError:
            continue

        documents[document_id] = {
            "document_id": document_id,
            "filename": record.get("filename", f"{document_id}.txt"),
            "file_type": record.get("file_type", ""),
            "source": "uploaded",
            "text": text,
            "word_count": record.get(
                "word_count", len(text.split())
            )
        }

    return documents


def get_storage_stats():
    """Return persistent storage statistics."""
    metadata = load_document_metadata()

    original_size = 0
    extracted_size = 0

    for record in metadata:
        original_value = record.get("original_file")
        extracted_value = record.get("extracted_file")
        original_path = (BASE_DIR / original_value).resolve() if original_value else None
        extracted_path = (BASE_DIR / extracted_value).resolve() if extracted_value else None

        if original_path and BASE_DIR.resolve() in original_path.parents and original_path.exists():
            original_size += original_path.stat().st_size

        if extracted_path and BASE_DIR.resolve() in extracted_path.parents and extracted_path.exists():
            extracted_size += extracted_path.stat().st_size

    return {
        "total_uploaded": len(metadata),
        "original_size": original_size,
        "extracted_size": extracted_size
    }
