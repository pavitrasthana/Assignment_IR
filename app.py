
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

from modules.preprocessing import (
    preprocess_text,
    compare_stemming_lemmatization
)


# --------------------------------------------------
# 1. APPLICATION CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
DOCUMENT_DIR = DATASET_DIR / "documents"

st.set_page_config(
    page_title="Information Retrieval System",
    page_icon="🔍",
    layout="wide"
)


# --------------------------------------------------
# 2. INITIALIZE STORAGE AND SESSION STATE
# --------------------------------------------------

initialize_storage()

if "documents" not in st.session_state:

    cranfield_documents = load_cranfield_documents(
        DOCUMENT_DIR
    )

    uploaded_documents = load_stored_documents()

    st.session_state.documents = {
        **cranfield_documents,
        **uploaded_documents
    }


if "preprocessing_result" not in st.session_state:
    st.session_state.preprocessing_result = None

if "preprocessing_document_id" not in st.session_state:
    st.session_state.preprocessing_document_id = None


# --------------------------------------------------
# 3. HEADER
# --------------------------------------------------

st.title("Information Retrieval System")

st.caption(
    "BITS Pilani | MTech Data Science & Engineering | Assignment 1"
)

st.divider()


# --------------------------------------------------
# 4. SIDEBAR NAVIGATION
# --------------------------------------------------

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


# --------------------------------------------------
# 5. DOCUMENT COLLECTION PAGE
# --------------------------------------------------

if page == "Document Collection":

    st.header("Document Collection")

    documents = st.session_state.documents

    total_documents = len(documents)

    cranfield_count = sum(
        1 for doc in documents.values()
        if doc["source"] == "cranfield"
    )

    uploaded_count = total_documents - cranfield_count

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Documents", total_documents)
    col2.metric("Cranfield Documents", cranfield_count)
    col3.metric("Uploaded Documents", uploaded_count)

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

            st.warning("Please select documents first.")

        else:

            success_count = 0
            duplicate_count = 0
            failed_files = []

            progress = st.progress(0)

            for i, uploaded_file in enumerate(uploaded_files):

                try:

                    extracted_text = extract_uploaded_file(
                        uploaded_file
                    )

                    document_id, status = save_document(
                        uploaded_file,
                        extracted_text
                    )

                    if status == "duplicate":

                        duplicate_count += 1

                    else:

                        extension = Path(
                            uploaded_file.name
                        ).suffix.lower().replace(".", "")

                        st.session_state.documents[document_id] = {

                            "document_id": document_id,
                            "filename": uploaded_file.name,
                            "file_type": extension,
                            "source": "uploaded",
                            "text": extracted_text,
                            "word_count": len(extracted_text.split())
                        }

                        success_count += 1

                except Exception as error:

                    failed_files.append(
                        f"{uploaded_file.name}: {error}"
                    )

                progress.progress(
                    (i + 1) / len(uploaded_files)
                )

            if success_count:
                st.success(
                    f"{success_count} documents saved permanently."
                )

            if duplicate_count:
                st.info(
                    f"{duplicate_count} duplicate documents skipped."
                )

            for error in failed_files:
                st.error(error)

    # ----------------------------------------------
    # DOCUMENT TABLE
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
            "Select a document to preview",
            list(documents.keys()),
            format_func=lambda doc_id: (
                f"{documents[doc_id]['filename']} ({doc_id})"
            ),
            key="collection_preview_select"
        )

        selected_document = documents[selected_id]

        st.write(f"**Filename:** {selected_document['filename']}")
        st.write(f"**Format:** {selected_document['file_type'].upper()}")
        st.write(f"**Word Count:** {selected_document['word_count']}")

        st.text_area(
            "Extracted Document Text",
            value=selected_document["text"],
            height=350,
            disabled=True
        )

    # ----------------------------------------------
    # STORAGE STATISTICS
    # ----------------------------------------------

    st.divider()

    st.subheader("Persistent Storage")

    storage_stats = get_storage_stats()

    storage_col1, storage_col2, storage_col3 = st.columns(3)

    storage_col1.metric(
        "Stored Uploads",
        storage_stats["total_uploaded"]
    )

    storage_col2.metric(
        "Original File Size",
        f"{storage_stats['original_size'] / 1024:.2f} KB"
    )

    storage_col3.metric(
        "Extracted Text Size",
        f"{storage_stats['extracted_size'] / 1024:.2f} KB"
    )


# --------------------------------------------------
# 6. TEXT PREPROCESSING PAGE
# --------------------------------------------------

elif page == "Text Preprocessing":

    st.header("Text Preprocessing")

    st.write(
        "Configure preprocessing options and observe how "
        "each operation transforms the selected document."
    )

    documents = st.session_state.documents

    if not documents:

        st.warning("No documents are available. Add documents first.")

    else:

        # ------------------------------------------
        # DOCUMENT SELECTION
        # ------------------------------------------

        document_ids = list(documents.keys())

        selected_id = st.selectbox(
            "Select a document",
            document_ids,
            format_func=lambda doc_id: (
                f"{documents[doc_id]['filename']} ({doc_id})"
            ),
            key="preprocessing_document_select"
        )

        selected_document = documents[selected_id]

        original_text = selected_document["text"]

        st.caption(
            f"Selected: {selected_document['filename']} | "
            f"Format: {selected_document['file_type'].upper()}"
        )

        with st.expander("View original document text"):
            st.text_area(
                "Original Text",
                value=original_text,
                height=200,
                disabled=True,
                key="preprocessing_original_text"
            )

        st.divider()

        # ------------------------------------------
        # PREPROCESSING OPTIONS
        # ------------------------------------------

        st.subheader("Preprocessing Configuration")

        col1, col2 = st.columns(2)

        with col1:

            lowercase = st.checkbox(
                "Convert to lowercase",
                value=True,
                key="preprocess_lowercase"
            )

            remove_punctuation = st.checkbox(
                "Remove punctuation",
                value=True,
                key="preprocess_punctuation"
            )

            remove_stopwords = st.checkbox(
                "Remove stopwords",
                value=True,
                key="preprocess_stopwords"
            )

        with col2:

            hyphen_method = st.selectbox(
                "Hyphen handling",
                ["split", "keep"],
                format_func=lambda value: (
                    "Split hyphenated words"
                    if value == "split"
                    else "Keep hyphenated words"
                ),
                key="preprocess_hyphen"
            )

            normalization = st.selectbox(
                "Word normalization",
                [
                    "none",
                    "stemming",
                    "lemmatization"
                ],
                format_func=lambda value: {
                    "none": "No normalization",
                    "stemming": "Stemming",
                    "lemmatization": "Lemmatization"
                }[value],
                key="preprocess_normalization"
            )

        st.caption(
            "Stemming and lemmatization are mutually exclusive "
            "normalization options."
        )

        # ------------------------------------------
        # RUN PREPROCESSING
        # ------------------------------------------

        if st.button(
            "Run Preprocessing",
            type="primary",
            key="run_preprocessing"
        ):

            result = preprocess_text(
                original_text,
                lowercase=lowercase,
                punctuation=remove_punctuation,
                stopword_removal=remove_stopwords,
                hyphen_method=hyphen_method,
                normalization=normalization
            )

            st.session_state.preprocessing_result = result

            st.session_state.preprocessing_document_id = selected_id

        # ------------------------------------------
        # DISPLAY PREPROCESSING OUTPUT
        # ------------------------------------------

        result = st.session_state.preprocessing_result

        if (
            result is not None
            and st.session_state.preprocessing_document_id == selected_id
        ):

            st.divider()

            st.subheader("Preprocessing Output")

            metric1, metric2, metric3, metric4 = st.columns(4)

            metric1.metric(
                "Original Words",
                result["original_word_count"]
            )

            metric2.metric(
                "Tokens",
                result["token_count"]
            )

            metric3.metric(
                "Final Words",
                result["final_word_count"]
            )

            metric4.metric(
                "Unique Terms",
                result["unique_terms"]
            )

            st.divider()

            st.markdown("**1. Tokens after tokenization and hyphen handling**")

            st.text_area(
                "Tokens",
                value=" ".join(result["tokens"]),
                height=120,
                disabled=True,
                key="output_tokens"
            )

            st.markdown("**2. Tokens after stopword removal**")

            st.text_area(
                "After Stopword Removal",
                value=" ".join(result["tokens_after_stopwords"]),
                height=120,
                disabled=True,
                key="output_stopwords"
            )

            st.markdown("**3. Final processed tokens**")

            st.text_area(
                "Final Processed Text",
                value=result["processed_text"],
                height=150,
                disabled=True,
                key="output_processed"
            )

            st.success(
                f"Preprocessing completed using "
                f"'{normalization}' normalization."
            )

        # ------------------------------------------
        # STEMMING VS LEMMATIZATION
        # ------------------------------------------

        st.divider()

        st.subheader("Stemming vs Lemmatization")

        st.write(
            "This experiment processes the same document using both "
            "techniques with identical lowercasing, punctuation, "
            "stopword, and hyphen settings."
        )

        if st.button(
            "Compare Stemming and Lemmatization",
            key="compare_normalization"
        ):

            comparison = compare_stemming_lemmatization(
                original_text
            )

            st.session_state.normalization_comparison = comparison
            st.session_state.normalization_comparison_document = selected_id

        comparison = st.session_state.get(
            "normalization_comparison"
        )

        comparison_document = st.session_state.get(
            "normalization_comparison_document"
        )

        if comparison is not None and comparison_document == selected_id:

            stemming_result = comparison["stemming"]
            lemmatization_result = comparison["lemmatization"]

            stem_col, lemma_col = st.columns(2)

            with stem_col:

                st.markdown("**Stemming (Porter Stemmer)**")

                st.text_area(
                    "Stemmed Tokens",
                    value=" ".join(
                        stemming_result["processed_tokens"]
                    ),
                    height=180,
                    disabled=True,
                    key="comparison_stemming"
                )

                st.metric(
                    "Unique Stemmed Terms",
                    stemming_result["unique_terms"]
                )

            with lemma_col:

                st.markdown("**Lemmatization (WordNet)**")

                st.text_area(
                    "Lemmatized Tokens",
                    value=" ".join(
                        lemmatization_result["processed_tokens"]
                    ),
                    height=180,
                    disabled=True,
                    key="comparison_lemmatization"
                )

                st.metric(
                    "Unique Lemmatized Terms",
                    lemmatization_result["unique_terms"]
                )

            st.info(
                "A difference in the number of unique terms shows "
                "how each technique normalizes vocabulary. It does "
                "not, by itself, prove which technique gives better "
                "retrieval quality. We will evaluate retrieval "
                "effectiveness in the experiment phase."
            )


# --------------------------------------------------
# 7. PLACEHOLDER PAGES FOR FUTURE MODULES
# --------------------------------------------------

elif page == "Index Explorer":

    st.header("Index Explorer")

    st.info(
        "Inverted index creation and exploration will be implemented "
        "in the next phase."
    )


elif page == "Search":

    st.header("Search Documents")

    st.info(
        "Search functionality will be implemented in a later phase."
    )


elif page == "Phrase Search":

    st.header("Phrase Search")

    st.info(
        "Biword and positional indexes will be implemented later."
    )


elif page == "BST vs B-Tree":

    st.header("Dictionary Search")

    st.info(
        "BST and B-Tree comparison will be implemented later."
    )


elif page == "Tolerant Retrieval":

    st.header("Tolerant Retrieval")

    st.info(
        "Wildcard and spelling correction will be implemented later."
    )


elif page == "Experimental Results":

    st.header("Experimental Results")

    st.info(
        "Experimental dashboard and compulsory inferences "
        "will be implemented later."
    )
