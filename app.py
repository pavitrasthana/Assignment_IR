
import streamlit as st
import pandas as pd

from pathlib import Path

from modules.document_loader import (
    load_cranfield_documents,
    extract_uploaded_file
)

from modules.storage_manager import (
    initialize_storage,
    load_stored_documents,
    save_document,
    get_storage_stats
)


# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
DOCUMENT_DIR = DATASET_DIR / "documents"

st.set_page_config(
    page_title="Information Retrieval System",
    page_icon="🔍",
    layout="wide"
)


# ==================================================
# 2. INITIALIZE PERSISTENT STORAGE
# ==================================================

initialize_storage()


# ==================================================
# 3. INITIALIZE SESSION STATE
# ==================================================

if "documents" not in st.session_state:

    cranfield_documents = load_cranfield_documents(
        DOCUMENT_DIR
    )

    uploaded_documents = load_stored_documents()

    # Combine benchmark documents and persisted uploads.
    st.session_state.documents = {
        **cranfield_documents,
        **uploaded_documents
    }


# ==================================================
# 4. HEADER
# ==================================================

st.title("Information Retrieval System")

st.caption(
    "BITS Pilani | MTech Data Science & Engineering | Assignment 1"
)

st.divider()


# ==================================================
# 5. SIDEBAR NAVIGATION
# ==================================================

page = st.sidebar.radio(
    "Navigation",
    [
        "Document Collection",
        "Text Preprocessing",
        "Index Explorer",
        "Search",
        "Phrase Search",
        "BST vs B-Tree",
        "Tolerant Retrieval",
        "Experimental Results"
    ]
)


# ==================================================
# 6. DOCUMENT COLLECTION
# ==================================================

if page == "Document Collection":

    st.header("Document Collection")

    documents = st.session_state.documents

    # ----------------------------------------------
    # DOCUMENT STATISTICS
    # ----------------------------------------------

    total_documents = len(documents)

    cranfield_count = sum(
        1
        for doc in documents.values()
        if doc["source"] == "cranfield"
    )

    uploaded_count = sum(
        1
        for doc in documents.values()
        if doc["source"] == "uploaded"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Documents",
        total_documents
    )

    col2.metric(
        "Cranfield Documents",
        cranfield_count
    )

    col3.metric(
        "Uploaded Documents",
        uploaded_count
    )

    st.divider()

    # ----------------------------------------------
    # DOCUMENT UPLOADER
    # ----------------------------------------------

    st.subheader("Upload Documents")

    uploaded_files = st.file_uploader(
        "Select documents to upload",
        type=[
            "pdf",
            "docx",
            "txt",
            "csv",
            "xlsx",
            "xlsm"
        ],
        accept_multiple_files=True,
        key="document_uploader"
    )

    if st.button(
        "Process and Add Documents",
        type="primary"
    ):

        if not uploaded_files:

            st.warning(
                "Please select documents first."
            )

        else:

            success_count = 0
            duplicate_count = 0
            failed_files = []

            progress = st.progress(0)

            status_text = st.empty()

            for i, uploaded_file in enumerate(uploaded_files):

                try:

                    status_text.write(
                        f"Processing: {uploaded_file.name}"
                    )

                    # Step 1: Extract document text.
                    extracted_text = extract_uploaded_file(
                        uploaded_file
                    )

                    # Step 2: Save original file and extracted text.
                    # save_document returns (document_id, status).
                    document_id, status = save_document(
                        uploaded_file,
                        extracted_text
                    )

                    # Step 3: Handle duplicate documents.
                    if status == "duplicate":

                        duplicate_count += 1

                    else:

                        extension = (
                            Path(uploaded_file.name)
                            .suffix
                            .lower()
                            .replace(".", "")
                        )

                        # Step 4: Add saved document to session.
                        st.session_state.documents[document_id] = {

                            "document_id": document_id,

                            "filename": uploaded_file.name,

                            "file_type": extension,

                            "source": "uploaded",

                            "text": extracted_text,

                            "word_count": len(
                                extracted_text.split()
                            )
                        }

                        success_count += 1

                except Exception as error:

                    failed_files.append(
                        f"{uploaded_file.name}: {error}"
                    )

                progress.progress(
                    (i + 1) / len(uploaded_files)
                )

            status_text.empty()

            # --------------------------------------
            # UPLOAD RESULTS
            # --------------------------------------

            if success_count > 0:

                st.success(
                    f"Successfully saved {success_count} document(s) permanently."
                )

            if duplicate_count > 0:

                st.info(
                    f"Skipped {duplicate_count} duplicate document(s)."
                )

            if failed_files:

                st.error(
                    f"{len(failed_files)} document(s) failed."
                )

                for error in failed_files:
                    st.error(error)

            if success_count == 0 and duplicate_count == 0 and not failed_files:

                st.warning(
                    "No documents were processed."
                )

    # ----------------------------------------------
    # PERSISTENT STORAGE STATISTICS
    # ----------------------------------------------

    st.divider()

    st.subheader("Persistent Storage")

    storage_stats = get_storage_stats()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Stored Uploads",
        storage_stats["total_uploaded"]
    )

    col2.metric(
        "Original File Size",
        f"{storage_stats['original_size'] / 1024:.2f} KB"
    )

    col3.metric(
        "Extracted Text Size",
        f"{storage_stats['extracted_size'] / 1024:.2f} KB"
    )

    # ----------------------------------------------
    # AVAILABLE DOCUMENTS
    # ----------------------------------------------

    st.divider()

    st.subheader("Available Documents")

    documents = st.session_state.documents

    document_data = []

    for doc_id, doc in documents.items():

        document_data.append({

            "Document ID": doc_id,

            "Filename": doc["filename"],

            "Format": doc["file_type"].upper(),

            "Source": doc["source"],

            "Word Count": doc["word_count"]

        })

    dataframe = pd.DataFrame(document_data)

    st.dataframe(
        dataframe,
        use_container_width=True,
        hide_index=True
    )

    # ----------------------------------------------
    # DOCUMENT PREVIEW
    # ----------------------------------------------

    st.divider()

    st.subheader("Document Preview")

    if documents:

        selected_id = st.selectbox(
            "Select a document",
            list(documents.keys()),
            format_func=lambda doc_id: (
                f"{documents[doc_id]['filename']} ({doc_id})"
            )
        )

        selected_document = documents[selected_id]

        st.write(
            f"**Filename:** {selected_document['filename']}"
        )

        st.write(
            f"**Format:** {selected_document['file_type'].upper()}"
        )

        st.write(
            f"**Source:** {selected_document['source']}"
        )

        st.write(
            f"**Word Count:** {selected_document['word_count']}"
        )

        st.text_area(
            "Extracted Document Text",
            value=selected_document["text"],
            height=350,
            disabled=True
        )

    else:

        st.info(
            "No documents are currently available."
        )


# ==================================================
# 7. TEXT PREPROCESSING
# ==================================================

elif page == "Text Preprocessing":

    st.header("Text Preprocessing")

    st.info(
        "Preprocessing module will be implemented in the next phase."
    )


# ==================================================
# 8. INDEX EXPLORER
# ==================================================

elif page == "Index Explorer":

    st.header("Index Explorer")

    st.info(
        "Inverted index will be implemented in the next phase."
    )


# ==================================================
# 9. SEARCH
# ==================================================

elif page == "Search":

    st.header("Search Documents")

    st.info(
        "Search functionality will be implemented later."
    )


# ==================================================
# 10. PHRASE SEARCH
# ==================================================

elif page == "Phrase Search":

    st.header("Phrase Search")

    st.info(
        "Biword and positional indexes will be implemented later."
    )


# ==================================================
# 11. BST VS B-TREE
# ==================================================

elif page == "BST vs B-Tree":

    st.header("Dictionary Search")

    st.info(
        "BST and B-Tree comparison will be implemented later."
    )


# ==================================================
# 12. TOLERANT RETRIEVAL
# ==================================================

elif page == "Tolerant Retrieval":

    st.header("Tolerant Retrieval")

    st.info(
        "Wildcard and spelling correction will be implemented later."
    )


# ==================================================
# 13. EXPERIMENTAL RESULTS
# ==================================================

elif page == "Experimental Results":

    st.header("Experimental Results")

    st.info(
        "Experimental dashboard will be implemented later."
    )
