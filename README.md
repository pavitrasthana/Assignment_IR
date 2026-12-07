# Information Retrieval System

An interactive Streamlit-based Information Retrieval (IR) application developed for the BITS Pilani M.Tech Data Science & Engineering — Information Retrieval Assignment 1.

> **Current status:** Document collection, multi-format upload/extraction, persistent local upload storage, and text preprocessing are implemented. Indexing, retrieval, phrase search, tree comparisons, tolerant retrieval, and the experimental dashboard are planned. Unimplemented pages may currently show placeholder messages.

## 1. Features

### Implemented
- Download and prepare the Cranfield document collection using the included dataset downloader.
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
- ir_datasets (Cranfield dataset download)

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
├── scripts/
│   └── download_dataset.py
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

The `dataset/documents/` files are downloaded locally by the setup script; they do not need to be committed to the Git repository. The application creates the runtime `storage/` directories and metadata file when it starts. The project structure may expand as more IR modules are implemented.

## 4. Prerequisites
- Python 3.10 or later
- Git
- Internet access to install Python packages, download the Cranfield collection, and obtain NLTK language resources on first run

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

Replace the placeholder URL with your GitHub repository URL.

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

The requirements file includes `ir-datasets`, which is used by the Cranfield dataset download script.

## 8. Download the Dataset (Required First-Time Setup)

The Cranfield documents are **not stored in this Git repository**. Each user must download the dataset once after installing the dependencies.

From the repository root (the directory containing `app.py`), run:

```bash
python scripts/download_dataset.py
```

The script downloads/prepares the Cranfield collection and places the document text files in:

```text
dataset/documents/
```

Wait for the script to finish before starting the Streamlit application. You do not need to run the downloader every time you launch the app. Once the dataset files are present, they remain available locally.

If the downloader fails, check your internet connection and confirm that the virtual environment is active and `ir-datasets` was installed:

```bash
pip show ir-datasets
```

Then retry:

```bash
python scripts/download_dataset.py
```

## 9. Run the Application

Run this command from the repository root after completing the dataset download:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, normally:

```text
http://localhost:8501
```

Stop the application with `Ctrl + C` in the terminal.

### Quick setup summary

For a fresh clone on Windows Command Prompt:

```bat
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd ASG_IR

python -m venv venv
venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt

python scripts/download_dataset.py

streamlit run app.py
```

For macOS/Linux, use `python3 -m venv venv` and `source venv/bin/activate` when creating and activating the environment.

## 10. First-Run NLTK Resources

The preprocessing module checks for and downloads required NLTK resources when it is imported. These include English stopwords, WordNet, Open Multilingual WordNet data, and the English averaged-perceptron POS tagger.

An internet connection is required the first time these resources are needed. If automatic download is blocked, run:

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('averaged_perceptron_tagger_eng')"
```

Then restart the app.

## 11. Using the Application

### A. Document Collection
1. Complete the dataset download in Section 8.
2. Run the application.
3. Open **Document Collection** from the sidebar.
4. Review the loaded document count.
5. Select one or more supported files in the uploader.
6. Click **Process and Add Documents**.
7. Review upload results and the available-documents table.
8. Select a document to preview extracted text.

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

## 12. Dataset Notes

The downloader prepares the Cranfield collection under:

```text
dataset/documents/
```

The application loads every `.txt` file directly inside that directory. The current project uses 100 Cranfield text documents.

The uploader additionally supports PDF, DOCX, TXT, CSV, XLSX, and XLSM. The assignment asks for at least 50 documents and a collection that includes formats such as Excel, PDF, and Word. Ensure the final dataset and demo evidence demonstrate multi-format ingestion; the Cranfield TXT files alone do not demonstrate that requirement.

The Cranfield collection is downloaded separately rather than committed to this repository. Users need internet access for the initial download. Check the dataset's applicable terms before redistributing or repackaging it.

## 13. Storage and Git Recommendations

Runtime uploads, extracted documents, and local metadata should generally not be committed to a public repository. The downloaded Cranfield data can also be excluded from Git because users obtain it through the downloader.

A suggested `.gitignore` is:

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

# Downloaded dataset
dataset/documents/*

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

If you use this `.gitignore`, add `dataset/documents/.gitkeep` if you want Git to retain the empty dataset directory. The downloader should create the directory if it does not exist.

The app creates the storage directories automatically. If you want Git to retain empty storage directories, add a `.gitkeep` file inside each directory.

Do not commit private documents, credentials, API keys, or sensitive uploaded content.

## 14. Troubleshooting

### `ModuleNotFoundError`
Activate the virtual environment and run:

```bash
pip install -r requirements.txt
```

### Dataset directory not found or empty
Run the downloader from the repository root:

```bash
python scripts/download_dataset.py
```

Confirm that `.txt` files are present in `dataset/documents/`.

### Dataset download fails
Check internet access, activate the project virtual environment, confirm `ir-datasets` is installed, and retry the downloader.

### NLTK resource or POS tagger error
Run the NLTK download command in Section 10 and restart Streamlit.

### PDF extraction errors
Check that the PDF is readable and contains selectable text. Image-only/scanned PDFs may require OCR, which is not currently included.

### Excel extraction errors
Confirm that the workbook is `.xlsx` or `.xlsm` and that `openpyxl` installed successfully.

### Port 8501 is already in use
Use another port:

```bash
streamlit run app.py --server.port 8502
```

## 15. Development Status

| Component | Status |
|---|---|
| Streamlit project setup and navigation | Implemented |
| Cranfield dataset download script | Implemented |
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

## 16. Assignment Context

This project is being developed for the BITS Pilani Work Integrated Learning Programmes Division, M.Tech Data Science & Engineering, Information Retrieval (Merged) Assignment 1.

The assignment requires an interactive Streamlit workflow, at least 50 documents including multiple document formats, preprocessing, phrase-query indexing, BST and B-Tree comparison, tolerant retrieval, experimental evidence, and written inferences.

The final submission should include the Streamlit application code, dataset or dataset download instructions, report, screenshots or demo recording, and installation/run instructions.

## 17. License

Add a license for your own code and verify the redistribution terms of datasets and third-party materials before publishing the repository.
