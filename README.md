# Information Retrieval System

An interactive Streamlit-based Information Retrieval (IR) application developed for the BITS Pilani M.Tech Data Science & Engineering — Information Retrieval Assignment 1.

> **Current status:** Document collection, multi-format upload/extraction, persistent local upload storage, and text preprocessing are implemented. Indexing, retrieval, phrase search, tree comparisons, tolerant retrieval, and the experimental dashboard are planned. Unimplemented pages may currently show placeholders.

## 1. Features

### Implemented
- Load Cranfield `.txt` documents from `dataset/documents/`.
- Upload and extract text from PDF, DOCX, TXT, CSV, XLSX, and XLSM files.
- Preview extracted document text in Streamlit.
- Persist uploaded originals and extracted text locally.
- Detect duplicate uploads using SHA-256 hashes.
- Configure lowercasing, tokenization, punctuation removal, stopword removal, and hyphen handling.
- Apply Porter stemming or WordNet lemmatization with POS tagging.
- Compare stemming and lemmatization outputs side by side.

### Planned
- Inverted index construction and exploration.
- Query processing and document retrieval.
- Retrieval-quality evaluation.
- Biword and positional phrase indexes.
- Binary Search Tree (BST) and B-Tree dictionary comparison.
- Tolerant retrieval, such as spelling correction or wildcard queries.
- Experimental results dashboard and assignment inferences.

## 2. Technology Stack
- Python
- Streamlit
- Pandas
- PyMuPDF
- python-docx
- openpyxl
- NLTK

## 3. Project Structure

```text
ASG_IR/
├── app.py
├── requirements.txt
├── README.md
├── modules/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── storage_manager.py
│   └── preprocessing.py
├── dataset/
│   └── documents/
│       ├── 1.txt
│       ├── 2.txt
│       └── ...
└── storage/
    ├── uploads/
    ├── extracted_text/
    └── documents.json
```

The application creates the runtime `storage/` directories and metadata file when it starts. The project structure may expand as more IR modules are implemented.

## 4. Prerequisites
- Python 3.10 or later
- Git
- Internet access on the first run for downloading NLTK language resources

Check Python:

```bash
python --version
```

If your system uses `python3`, substitute it for `python` in the commands below.

## 5. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd ASG_IR
```

Replace the placeholder URL with your GitHub repository URL. Confirm that `dataset/documents/` exists after cloning; the current app expects this directory.

## 6. Create and Activate a Virtual Environment

### Windows — Command Prompt

```bat
python -m venv venv
venv\Scripts\activate
```

### Windows — PowerShell

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

## 7. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The requirements file covers the currently implemented modules. Add dependencies there as future features are developed.

## 8. Run the Application

Run this command from the repository root (the folder containing `app.py`):

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, normally:

```text
http://localhost:8501
```

Stop the application with `Ctrl + C` in the terminal.

## 9. First-Run NLTK Resources

The preprocessing module checks for and downloads required NLTK resources when it is imported. These include English stopwords, WordNet, Open Multilingual WordNet data, and the English averaged-perceptron POS tagger.

An internet connection is required the first time these resources are needed. If automatic download is blocked, run:

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('averaged_perceptron_tagger_eng')"
```

Then restart the app.

## 10. Using the Application

### A. Document Collection
1. Open **Document Collection** from the sidebar.
2. Review the loaded document count.
3. Select one or more supported files in the uploader.
4. Click **Process and Add Documents**.
5. Review upload results and the available-documents table.
6. Select a document to preview extracted text.

Uploaded originals are saved under `storage/uploads/`; extracted text is saved under `storage/extracted_text/`; metadata is stored in `storage/documents.json`.

Uploads are local to the machine or environment running the app. They are not automatically synchronized between different users or deployments.

### B. Text Preprocessing
1. Open **Text Preprocessing**.
2. Select a document.
3. Configure lowercasing, punctuation removal, stopword removal, hyphen handling, and normalization.
4. Click **Run Preprocessing**.
5. Inspect tokenization, stopword-removal, and final-token outputs.
6. Click **Compare Stemming and Lemmatization** to compare both transformations.

The current comparison displays vocabulary transformations. It does not yet calculate retrieval effectiveness; that evaluation will be implemented with the retrieval components. The number of unique terms alone is not a retrieval-quality score.

## 11. Dataset Notes

The application loads every `.txt` file directly inside:

```text
dataset/documents/
```

The current project collection contains 100 Cranfield text documents. Keep these files in this location when sharing or cloning the repository.

The uploader additionally supports PDF, DOCX, TXT, CSV, XLSX, and XLSM. The assignment asks for at least 50 documents and a collection that includes formats such as Excel, PDF, and Word. Ensure the final dataset and demo evidence demonstrate multi-format ingestion; the Cranfield TXT files alone do not demonstrate that requirement.

Check the license and redistribution terms of any dataset before publishing it in a public repository.

## 12. Storage and Git Recommendations

Runtime uploads, extracted documents, and local metadata should generally not be committed to a public repository. A suggested `.gitignore` is:

```gitignore
# Virtual environments
venv/
.venv/
env/

# Python cache
__pycache__/
*.py[cod]

# Streamlit secrets
.streamlit/secrets.toml

# Runtime uploads and extracted content
storage/uploads/*
storage/extracted_text/*
storage/documents.json
storage/documents.tmp
storage/documents_corrupted_backup.json

# Local environment files
.env

# IDE and OS files
.vscode/
.idea/
.DS_Store
Thumbs.db
```

The app creates the storage directories automatically. If you want Git to retain empty storage directories, add a `.gitkeep` file inside each directory.

Do not commit private documents, credentials, API keys, or sensitive uploaded content.

The `dataset/documents/` collection is separate from runtime uploads. Include it in the repository only if its license and repository size permit; otherwise document a separate dataset setup/download procedure.

## 13. Troubleshooting

### `ModuleNotFoundError`
Activate the virtual environment and run:

```bash
pip install -r requirements.txt
```

### Dataset directory not found
Run Streamlit from the project root and confirm that `dataset/documents/` exists.

### NLTK resource or POS tagger error
Run the NLTK download command in Section 9 and restart Streamlit.

### PDF extraction errors
Check that the PDF is readable and contains selectable text. Image-only/scanned PDFs may require OCR, which is not currently included.

### Excel extraction errors
Confirm that the workbook is `.xlsx` or `.xlsm` and that `openpyxl` installed successfully.

### Port 8501 is already in use
Use another port:

```bash
streamlit run app.py --server.port 8502
```

## 14. Development Status

| Component | Status |
|---|---|
| Streamlit project setup and navigation | Implemented |
| Document collection and upload | Implemented |
| Persistent upload storage and duplicate detection | Implemented |
| PDF, DOCX, TXT, CSV, XLSX, XLSM extraction | Implemented |
| Text preprocessing | Implemented |
| Stemming and lemmatization comparison | Implemented |
| Inverted index | Planned |
| Basic retrieval and evaluation | Planned |
| Biword and positional indexes | Planned |
| BST and B-Tree comparison | Planned |
| Tolerant retrieval | Planned |
| Experimental dashboard and inferences | Planned |

Update this table as each module is implemented and tested.

## 15. Assignment Context

This project is being developed for the BITS Pilani Work Integrated Learning Programmes Division, M.Tech Data Science & Engineering, Information Retrieval (Merged) Assignment 1.

The assignment requires an interactive Streamlit workflow, at least 50 documents including multiple document formats, preprocessing, phrase-query indexing, BST and B-Tree comparison, tolerant retrieval, experimental evidence, and written inferences.

The final submission should include the Streamlit application code, dataset, report, screenshots or demo recording, and installation/run instructions.

## 16. License

Add a license for your own code and verify the redistribution terms of datasets and third-party materials before publishing the repository.
