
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

from modules.indexing import IRIndex, config_key

from modules.phrase_search import (
    compare_phrase_search,
    find_false_positive_phrases
)

from modules.dictionary_trees import (
    build_trees,
    run_timing_experiment,
    sample_query_terms
)

from modules.tolerant_retrieval import (
    build_vocabulary,
    KGramIndex,
    correct_by_edit_distance,
    correct_by_kgram,
    correct_by_soundex,
    build_soundex_index,
    correct_query,
    soundex,
    run_tolerance_experiment
)

from modules.evaluation import (
    load_evaluation_data,
    run_configurations,
    NORMALIZATION_CONFIGS,
    ABLATION_CONFIGS
)

from modules import inferences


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

if "index_cache" not in st.session_state:
    st.session_state.index_cache = {}

# Results of every experiment, used by the Experimental Results page
if "results" not in st.session_state:
    st.session_state.results = {}


def collection_signature():
    """Changes whenever documents are added, so indexes are rebuilt."""

    return tuple(sorted(st.session_state.documents.keys()))


def get_index(config):
    """Build an index once per (collection, preprocessing config)."""

    key = (collection_signature(), config_key(config))

    if key not in st.session_state.index_cache:
        with st.spinner("Building indexes..."):
            st.session_state.index_cache[key] = IRIndex(
                st.session_state.documents,
                config
            )

    return st.session_state.index_cache[key]


def get_tolerant_structures():

    key = ("tolerant", collection_signature())

    if key not in st.session_state.index_cache:
        vocabulary = build_vocabulary(st.session_state.documents)
        st.session_state.index_cache[key] = (
            vocabulary,
            KGramIndex(vocabulary, k=2),
            build_soundex_index(vocabulary)
        )

    return st.session_state.index_cache[key]


def get_evaluation_data():

    return load_evaluation_data(
        DATASET_DIR,
        set(st.session_state.documents.keys())
    )


def doc_label(doc_id):

    document = st.session_state.documents[doc_id]

    return f"{document['filename']} ({doc_id})"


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


# Preprocessing used to build the inverted index, search and dictionary.
# The same pipeline is applied to queries.
with st.sidebar.expander("Index settings", expanded=False):

    st.caption(
        "Used by Index Explorer, Search and BST vs B-Tree. "
        "Queries are preprocessed the same way."
    )

    INDEX_CONFIG = {
        "lowercase": st.checkbox(
            "Lowercase", value=True, key="index_lowercase"
        ),
        "punctuation": True,
        "stopword_removal": st.checkbox(
            "Remove stopwords", value=True, key="index_stopwords"
        ),
        "hyphen_method": st.selectbox(
            "Hyphens", ["split", "keep"], key="index_hyphen"
        ),
        "normalization": st.selectbox(
            "Normalization",
            ["stemming", "lemmatization", "none"],
            key="index_normalization"
        )
    }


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
        width="stretch",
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

            stem_tokens = stemming_result["processed_tokens"]
            lemma_tokens = lemmatization_result["processed_tokens"]

            differences = pd.DataFrame(
                [
                    {
                        "Stemmed": stem,
                        "Lemmatized": lemma
                    }
                    for stem, lemma in zip(stem_tokens, lemma_tokens)
                    if stem != lemma
                ]
            ).drop_duplicates()

            st.markdown("**Words where the two techniques differ**")

            st.dataframe(
                differences.head(30),
                width="stretch",
                hide_index=True
            )

            st.info(
                "A difference in the number of unique terms shows "
                "how each technique normalizes vocabulary. It does "
                "not, by itself, prove which technique gives better "
                "retrieval quality, so the experiment below measures "
                "retrieval quality directly."
            )

        # ------------------------------------------
        # RETRIEVAL-QUALITY COMPARISON (CRANFIELD)
        # ------------------------------------------

        st.divider()

        st.subheader("Retrieval Quality: Stemming vs Lemmatization")

        st.write(
            "Every Cranfield query that has at least one relevant document "
            "in the collection is run against three indexes (no "
            "normalization, stemming, lemmatization). The ranked results "
            "(TF-IDF cosine) are scored against the Cranfield relevance "
            "judgements."
        )

        with st.expander("What do the measures mean?"):
            st.markdown(
                "- **P@k**: fraction of the top k results that are relevant\n"
                "- **R@10**: fraction of all relevant documents found in "
                "the top 10\n"
                "- **MAP**: mean average precision — rewards ranking "
                "relevant documents high; the main single-number measure\n"
                "- **MRR**: how early the first relevant document appears"
            )

        queries, relevant = get_evaluation_data()

        if not queries:

            st.warning(
                "Cranfield queries/qrels not found. Run "
                "`python scripts/download_dataset.py` first."
            )

        else:

            st.caption(f"{len(queries)} evaluation queries available.")

            if st.button(
                "Run Retrieval Evaluation",
                type="primary",
                key="run_normalization_eval"
            ):

                with st.spinner(
                    "Indexing and evaluating (lemmatization needs "
                    "POS tagging, so it takes a few seconds)..."
                ):
                    st.session_state.results["normalization"] = (
                        run_configurations(
                            st.session_state.documents,
                            NORMALIZATION_CONFIGS,
                            queries,
                            relevant
                        )
                    )

            normalization_results = st.session_state.results.get(
                "normalization"
            )

            if normalization_results is not None:

                st.dataframe(
                    normalization_results,
                    width="stretch",
                    hide_index=True
                )

                st.bar_chart(
                    normalization_results.set_index("configuration")[
                        ["P@5", "P@10", "R@10", "MAP", "MRR"]
                    ].T,
                    stack=False
                )

                st.success(
                    inferences.normalization_inference(
                        normalization_results
                    )
                )


# --------------------------------------------------
# 7. INDEX EXPLORER PAGE
# --------------------------------------------------

elif page == "Index Explorer":

    st.header("Index Explorer")

    st.write(
        "The inverted index maps every term to the list of documents "
        "that contain it (its postings list). Change the preprocessing in "
        "the sidebar under **Index settings** to see its effect."
    )

    index = get_index(INDEX_CONFIG)
    stats = index.stats()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Documents", stats["documents"])
    col2.metric("Tokens indexed", f"{stats['total_tokens']:,}")
    col3.metric("Vocabulary (terms)", f"{stats['vocabulary_size']:,}")
    col4.metric("Build time", f"{stats['build_time_ms']:.0f} ms")

    st.caption(
        "Settings: "
        + ", ".join(f"{key} = {value}" for key, value in INDEX_CONFIG.items())
    )

    st.divider()

    # ----------------------------------------------
    # EFFECT OF EACH PREPROCESSING STEP
    # ----------------------------------------------

    st.subheader("Effect of Preprocessing on the Index")

    if st.button("Compare preprocessing pipelines", key="compare_pipelines"):

        rows = []

        for name, config in ABLATION_CONFIGS.items():

            pipeline_index = get_index(config)
            pipeline_stats = pipeline_index.stats()

            rows.append({
                "pipeline": name,
                "tokens": pipeline_stats["total_tokens"],
                "vocabulary": pipeline_stats["vocabulary_size"],
                "avg postings length": round(
                    pipeline_stats["total_tokens"]
                    / max(pipeline_stats["vocabulary_size"], 1), 2
                ),
                "build time (ms)": round(pipeline_stats["build_time_ms"], 1)
            })

        st.session_state.results["pipelines"] = pd.DataFrame(rows)

    pipelines = st.session_state.results.get("pipelines")

    if pipelines is not None:

        st.dataframe(pipelines, width="stretch", hide_index=True)

        st.bar_chart(pipelines.set_index("pipeline")["vocabulary"])

        st.caption(
            "Each step shrinks the vocabulary: stop word removal mainly "
            "cuts tokens, while stemming/lemmatization merge word variants "
            "into one term."
        )

    st.divider()

    # ----------------------------------------------
    # DICTIONARY AND POSTINGS
    # ----------------------------------------------

    st.subheader("Dictionary and Postings Lists")

    term_filter = st.text_input(
        "Filter terms (prefix)",
        value="",
        key="index_term_filter"
    ).strip().lower()

    dictionary_rows = [
        {
            "term": term,
            "document frequency": len(postings),
            "collection frequency": sum(
                len(positions)
                for positions in index.positional_index[term].values()
            ),
            "postings (first 15)": ", ".join(postings[:15])
            + (" ..." if len(postings) > 15 else "")
        }
        for term, postings in sorted(index.inverted_index.items())
        if term.startswith(term_filter)
    ]

    dictionary_frame = pd.DataFrame(dictionary_rows)

    st.dataframe(
        dictionary_frame,
        width="stretch",
        hide_index=True,
        height=350
    )

    st.download_button(
        "Download inverted index (CSV)",
        dictionary_frame.to_csv(index=False).encode("utf-8"),
        file_name="inverted_index.csv",
        mime="text/csv"
    )

    st.markdown("**Most frequent terms (document frequency)**")

    top_terms = sorted(
        index.inverted_index.items(),
        key=lambda item: len(item[1]),
        reverse=True
    )[:20]

    if top_terms:
        st.bar_chart(
            pd.DataFrame(
                [(term, len(postings)) for term, postings in top_terms],
                columns=["term", "document frequency"]
            ).set_index("term")
        )

    st.divider()

    st.subheader("Inspect a Term")

    selected_term = st.selectbox(
        "Term",
        index.vocabulary,
        key="inspect_term"
    )

    if selected_term:

        postings = index.inverted_index[selected_term]

        st.write(
            f"**{selected_term}** appears in **{len(postings)}** documents "
            f"(idf = {index.idf[selected_term]:.3f})."
        )

        st.dataframe(
            pd.DataFrame([
                {
                    "document": doc_label(doc_id),
                    "term frequency": len(
                        index.positional_index[selected_term][doc_id]
                    ),
                    "positions": ", ".join(
                        map(str, index.positional_index[selected_term][doc_id])
                    )
                }
                for doc_id in postings
            ]),
            width="stretch",
            hide_index=True
        )


# --------------------------------------------------
# 8. SEARCH PAGE
# --------------------------------------------------

elif page == "Search":

    st.header("Search Documents")

    index = get_index(INDEX_CONFIG)

    mode = st.radio(
        "Retrieval model",
        ["Ranked (TF-IDF cosine)", "Boolean (AND / OR / NOT)"],
        horizontal=True,
        key="search_mode"
    )

    if mode.startswith("Boolean"):
        st.caption(
            "Example: `boundary AND layer AND NOT turbulent`. Words without "
            "an operator are joined with AND; operators apply left to right."
        )

    query = st.text_input(
        "Query",
        value="boundary layer flow over a flat plate",
        key="search_query"
    )

    top_k = st.slider("Results to show", 5, 50, 10, key="search_top_k")

    if query.strip():

        # Show the query passing through the same preprocessing as documents
        query_result = preprocess_text(query, **INDEX_CONFIG)

        with st.expander("Query preprocessing (intermediate output)",
                         expanded=True):

            st.write("**Tokens:**", " | ".join(query_result["tokens"]))
            st.write(
                "**After stopword removal:**",
                " | ".join(query_result["tokens_after_stopwords"])
            )
            st.write(
                "**Final query terms:**",
                " | ".join(query_result["processed_tokens"])
            )

            st.dataframe(
                pd.DataFrame([
                    {
                        "query term": term,
                        "in dictionary": term in index.inverted_index,
                        "document frequency": len(
                            index.inverted_index.get(term, [])
                        ),
                        "idf": round(index.idf.get(term, 0.0), 3)
                    }
                    for term in dict.fromkeys(query_result["processed_tokens"])
                ]),
                width="stretch",
                hide_index=True
            )

        if mode.startswith("Ranked"):

            results, _ = index.ranked_search(query, top_k=top_k)

            rows = [
                {
                    "rank": rank,
                    "document": doc_label(doc_id),
                    "score": round(score, 4),
                    "snippet": index.snippet(doc_id)
                }
                for rank, (doc_id, score) in enumerate(results, start=1)
            ]

        else:

            matches, steps = index.boolean_search(query)

            st.markdown("**Boolean evaluation steps**")

            st.dataframe(
                pd.DataFrame(steps),
                width="stretch",
                hide_index=True
            )

            rows = [
                {
                    "document": doc_label(doc_id),
                    "snippet": index.snippet(doc_id)
                }
                for doc_id in matches[:top_k]
            ]

            st.caption(f"{len(matches)} documents match.")

        st.subheader("Results")

        if rows:
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True
            )
        else:
            st.warning(
                "No documents found. If the query has a typo, try the "
                "Tolerant Retrieval page."
            )


# --------------------------------------------------
# 9. PHRASE SEARCH PAGE
# --------------------------------------------------

elif page == "Phrase Search":

    st.header("Phrase Search: Biword vs Positional Index")

    st.write(
        "A **biword index** stores every pair of consecutive terms. A "
        "phrase is split into biwords whose postings are intersected. "
        "A **positional index** stores the position of each term in each "
        "document, so it can check that the terms are really adjacent."
    )

    col1, col2 = st.columns(2)

    with col1:
        phrase_stopwords = st.checkbox(
            "Remove stopwords before indexing",
            value=False,
            key="phrase_stopwords",
            help=(
                "Usually off for phrase search: with stopwords removed, "
                "'wing in a slipstream' would match 'wing slipstream'."
            )
        )

    with col2:
        phrase_normalization = st.selectbox(
            "Normalization",
            ["none", "stemming", "lemmatization"],
            key="phrase_normalization"
        )

    phrase_config = {
        "lowercase": True,
        "punctuation": True,
        "stopword_removal": phrase_stopwords,
        "hyphen_method": "split",
        "normalization": phrase_normalization
    }

    phrase_index = get_index(phrase_config)
    phrase_stats = phrase_index.stats()

    col1, col2, col3 = st.columns(3)

    col1.metric("Terms (positional index)", f"{phrase_stats['vocabulary_size']:,}")
    col2.metric("Biwords (biword index)", f"{phrase_stats['biwords']:,}")
    col3.metric("Positional entries", f"{phrase_stats['positional_entries']:,}")

    # ----------------------------------------------
    # INDEX REPRESENTATIONS
    # ----------------------------------------------

    with st.expander("Index representations", expanded=False):

        sample_filter = st.text_input(
            "Show entries starting with",
            value="boundary",
            key="phrase_repr_filter"
        ).strip().lower()

        left, right = st.columns(2)

        with left:
            st.markdown("**Biword index** — biword → documents")
            st.dataframe(
                pd.DataFrame([
                    {"biword": biword, "documents": ", ".join(postings)}
                    for biword, postings in sorted(
                        phrase_index.biword_index.items()
                    )
                    if biword.startswith(sample_filter)
                ][:200]),
                width="stretch",
                hide_index=True,
                height=300
            )

        with right:
            st.markdown(
                "**Positional index** — term → {document: [positions]}"
            )
            st.dataframe(
                pd.DataFrame([
                    {
                        "term": term,
                        "postings": "; ".join(
                            f"{doc}: {positions}"
                            for doc, positions in postings.items()
                        )
                    }
                    for term, postings in sorted(
                        phrase_index.positional_index.items()
                    )
                    if term.startswith(sample_filter)
                ][:200]),
                width="stretch",
                hide_index=True,
                height=300
            )

    st.divider()

    # ----------------------------------------------
    # PHRASE QUERY
    # ----------------------------------------------

    st.subheader("Run a Phrase Query")

    examples_key = ("phrase_examples", collection_signature(),
                    config_key(phrase_config))

    if examples_key not in st.session_state.index_cache:
        st.session_state.index_cache[examples_key] = (
            find_false_positive_phrases(phrase_index, limit=10)
        )

    examples = st.session_state.index_cache[examples_key]

    with st.expander(
        "Phrases from this collection that produce biword false positives"
    ):
        st.dataframe(
            pd.DataFrame(examples),
            width="stretch",
            hide_index=True
        )

    phrase = st.text_input(
        "Phrase",
        value=examples[0]["phrase"] if examples else "boundary layer flow",
        key="phrase_query"
    )

    if phrase.strip():

        comparison = compare_phrase_search(phrase_index, phrase)
        biword = comparison["biword"]
        positional = comparison["positional"]

        st.write("**Query terms:**", " | ".join(biword["terms"]))

        left, right = st.columns(2)

        with left:

            st.markdown("#### Biword index")

            for item, postings in biword["postings"].items():
                st.write(f"`{item}` → {len(postings)} docs: "
                         f"{', '.join(postings[:20])}")

            st.metric("Documents returned", len(biword["matches"]))
            st.caption(f"Query time: {biword['time_ms']:.3f} ms")
            st.write(", ".join(biword["matches"]) or "—")

        with right:

            st.markdown("#### Positional index")

            for term, postings in positional["postings"].items():
                st.write(f"`{term}` → {len(postings)} docs")

            st.metric("Documents returned", len(positional["matches"]))
            st.caption(f"Query time: {positional['time_ms']:.3f} ms")
            st.write(
                ", ".join(
                    f"{doc} (pos {positional['match_positions'][doc]})"
                    for doc in positional["matches"]
                ) or "—"
            )

        if comparison["false_positives"]:

            st.error(
                f"**{len(comparison['false_positives'])} false positive(s)** "
                f"from the biword index: "
                f"{', '.join(comparison['false_positives'])}"
            )

            fp_labels = {
                doc_label(doc_id): doc_id
                for doc_id in comparison["false_positives"]
            }

            fp_doc = fp_labels[st.selectbox(
                "Inspect a false positive",
                list(fp_labels),
                key="fp_inspect"
            )]

            tokens = phrase_index.doc_tokens[fp_doc]
            terms = biword["terms"]

            st.write(
                "The biwords occur in this document, but not as one "
                "continuous phrase:"
            )

            for first, second in zip(terms, terms[1:]):

                spots = [
                    i for i in range(len(tokens) - 1)
                    if tokens[i] == first and tokens[i + 1] == second
                ]

                for spot in spots[:2]:
                    context = tokens[max(0, spot - 4):spot + 6]
                    st.write(
                        f"- `{first} {second}` at position {spot}: "
                        f"... {' '.join(context)} ..."
                    )

        elif len(biword["terms"]) <= 2:

            st.info(
                "For one- or two-word phrases the biword index is exact, "
                "so both indexes return the same documents. Try a phrase "
                "of three or more words."
            )

        else:

            st.success("Both indexes return the same documents for this phrase.")

        # Record the query for the experiment table
        log = st.session_state.results.setdefault("phrase_log", {})

        log[phrase.strip().lower()] = {
            "phrase": phrase.strip(),
            "terms": len(biword["terms"]),
            "biword results": len(biword["matches"]),
            "positional results": len(positional["matches"]),
            "false positives": len(comparison["false_positives"]),
            "biword time (ms)": round(biword["time_ms"], 3),
            "positional time (ms)": round(positional["time_ms"], 3)
        }

    st.divider()

    st.subheader("Phrase Query Experiment")

    if st.button("Run all example phrases", key="run_phrase_experiment"):

        log = st.session_state.results.setdefault("phrase_log", {})

        test_phrases = [row["phrase"] for row in examples] + [
            "boundary layer",
            "flat plate",
            "heat transfer",
            "boundary layer flow",
            "supersonic flow over",
            "slipstream"
        ]

        for test_phrase in test_phrases:

            result = compare_phrase_search(phrase_index, test_phrase)

            log[test_phrase.lower()] = {
                "phrase": test_phrase,
                "terms": len(result["biword"]["terms"]),
                "biword results": len(result["biword"]["matches"]),
                "positional results": len(result["positional"]["matches"]),
                "false positives": len(result["false_positives"]),
                "biword time (ms)": round(result["biword"]["time_ms"], 3),
                "positional time (ms)": round(
                    result["positional"]["time_ms"], 3
                )
            }

    log = st.session_state.results.get("phrase_log")

    if log:

        phrase_table = pd.DataFrame(log.values())

        st.dataframe(phrase_table, width="stretch", hide_index=True)

        st.info(inferences.phrase_inference(list(log.values())))


# --------------------------------------------------
# 10. BST VS B-TREE PAGE
# --------------------------------------------------

elif page == "BST vs B-Tree":

    st.header("Dictionary Search: Binary Search Tree vs B-Tree")

    st.write(
        "The dictionary (all index terms) is loaded into a Binary Search "
        "Tree and a B-Tree. Each key points to its postings list. "
        "**Search time** = locating the term; **retrieval time** = locating "
        "the term and fetching its documents. Each time is the median of "
        "repeated runs."
    )

    index = get_index(INDEX_CONFIG)

    col1, col2, col3 = st.columns(3)

    with col1:
        order_label = st.selectbox(
            "Insertion order",
            ["Random (typical case)", "Alphabetical (worst case for BST)"],
            key="tree_order"
        )

        insertion_order = "random" if order_label.startswith("Random") \
            else "sorted"

    with col2:
        min_degree = st.slider(
            "B-Tree minimum degree t", 2, 16, 3, key="tree_t",
            help="Each node holds between t-1 and 2t-1 keys."
        )

    with col3:
        repeats = st.slider(
            "Repetitions per query", 50, 1000, 200, step=50,
            key="tree_repeats"
        )

    trees = build_trees(index.inverted_index, insertion_order, t=min_degree)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Dictionary terms", trees["terms"])
    col2.metric("BST height", trees["bst_height"])
    col3.metric("B-Tree height", trees["btree_height"])
    col4.metric("B-Tree nodes", trees["btree_nodes"])

    st.caption(
        f"Build time — BST: {trees['bst_build_ms']:.1f} ms, "
        f"B-Tree: {trees['btree_build_ms']:.1f} ms"
    )

    st.divider()

    st.subheader("Search a Term")

    single_term = st.text_input("Term", value="flow", key="tree_single")

    if single_term.strip():

        term = preprocess_text(single_term, **INDEX_CONFIG)["processed_tokens"]
        term = term[0] if term else single_term.strip().lower()

        rows = run_timing_experiment(
            trees, [term], st.session_state.documents, repeats
        )

        st.write(f"Searched for index term **{term}**")
        st.dataframe(pd.DataFrame(rows), width="stretch",
                     hide_index=True)

        postings, _ = trees["btree"].search(term)

        if postings:
            st.write("Retrieved documents:", ", ".join(postings))

    st.divider()

    st.subheader("Experiment: Multiple Queries")

    custom_terms = st.text_input(
        "Query terms (comma-separated, leave empty for 20 random terms "
        "+ 5 terms not in the dictionary)",
        value="",
        key="tree_terms"
    )

    if st.button("Run timing experiment", type="primary", key="run_trees"):

        if custom_terms.strip():
            query_terms = []
            for raw in custom_terms.split(","):
                processed = preprocess_text(raw, **INDEX_CONFIG)[
                    "processed_tokens"
                ]
                query_terms.append(
                    processed[0] if processed else raw.strip().lower()
                )
        else:
            query_terms = sample_query_terms(set(index.vocabulary))

        rows = run_timing_experiment(
            trees, query_terms, st.session_state.documents, repeats
        )

        st.session_state.results.setdefault("trees", {})[
            "Random" if insertion_order == "random" else "Alphabetical"
        ] = {
            "table": pd.DataFrame(rows),
            "bst_height": trees["bst_height"],
            "btree_height": trees["btree_height"],
            "t": min_degree
        }

    tree_results = st.session_state.results.get("trees", {})

    for order_name, result in tree_results.items():

        st.markdown(f"#### {order_name} insertion "
                    f"(BST height {result['bst_height']}, "
                    f"B-Tree height {result['btree_height']}, t = {result['t']})")

        table = result["table"]

        st.dataframe(table, width="stretch", hide_index=True)

        summary = pd.DataFrame({
            "BST": [
                table["BST search (µs)"].mean(),
                table["BST retrieval (µs)"].mean(),
                table["BST comparisons"].mean()
            ],
            "B-Tree": [
                table["B-Tree search (µs)"].mean(),
                table["B-Tree retrieval (µs)"].mean(),
                table["B-Tree comparisons"].mean()
            ]
        }, index=["mean search (µs)", "mean retrieval (µs)",
                  "mean comparisons"]).round(3)

        st.dataframe(summary, width="stretch")

        st.bar_chart(
            table.set_index("query term")[
                ["BST search (µs)", "B-Tree search (µs)"]
            ],
            stack=False
        )

    if tree_results:
        st.info(inferences.tree_inference(tree_results))
        st.caption(
            "Tip: run the experiment once with random and once with "
            "alphabetical insertion order to compare both cases."
        )


# --------------------------------------------------
# 11. TOLERANT RETRIEVAL PAGE
# --------------------------------------------------

elif page == "Tolerant Retrieval":

    st.header("Tolerant Retrieval")

    st.write(
        "Handles imperfect queries using the raw (unstemmed) vocabulary: "
        "wildcards with a bigram (k = 2) index, spelling correction by edit "
        "distance, k-gram candidate shortlisting, and Soundex phonetic "
        "matching."
    )

    vocabulary, kgram_index, soundex_index = get_tolerant_structures()

    col1, col2 = st.columns(2)
    col1.metric("Vocabulary words", f"{len(vocabulary):,}")
    col2.metric("Distinct bigrams", f"{len(kgram_index.index):,}")

    tab_wild, tab_spell, tab_search, tab_experiment = st.tabs([
        "Wildcard queries",
        "Spelling & phonetic correction",
        "Corrected search",
        "Tolerance experiment"
    ])

    # ----------------------------------------------
    # WILDCARD
    # ----------------------------------------------

    with tab_wild:

        pattern = st.text_input(
            "Wildcard pattern (use *)",
            value="turb*",
            key="wildcard_pattern",
            help="Examples: turb*, *flow, b*ary, sl*str*m"
        )

        if pattern.strip():

            result = kgram_index.wildcard(pattern)

            st.write(
                "**Bigrams used:**",
                " ".join(f"`{gram}`" for gram in result["kgrams"]) or "—"
            )

            col1, col2, col3 = st.columns(3)
            col1.metric("Candidates from bigram index", result["candidates"])
            col2.metric("False candidates removed", result["false_candidates"])
            col3.metric("Matching words", len(result["matches"]))

            if result["matches"]:

                st.write(", ".join(result["matches"][:100]))

                wildcard_index = get_index(INDEX_CONFIG)
                expanded = " ".join(result["matches"])
                docs, _ = wildcard_index.ranked_search(expanded, top_k=10)

                st.markdown("**Documents for the expanded query (OR of matches)**")

                st.dataframe(
                    pd.DataFrame([
                        {"document": doc_label(doc_id), "score": round(score, 4),
                         "snippet": wildcard_index.snippet(doc_id)}
                        for doc_id, score in docs
                    ]),
                    width="stretch",
                    hide_index=True
                )

    # ----------------------------------------------
    # SPELLING
    # ----------------------------------------------

    with tab_spell:

        word = st.text_input(
            "Misspelled word",
            value="bondary",
            key="spell_word"
        ).strip().lower()

        if word:

            if word in vocabulary:
                st.success(f"'{word}' is in the vocabulary.")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("**Edit distance (exhaustive)**")
                st.dataframe(
                    pd.DataFrame(
                        correct_by_edit_distance(word, vocabulary),
                        columns=["suggestion", "distance", "frequency"]
                    ),
                    width="stretch",
                    hide_index=True
                )

            with col2:
                st.markdown("**K-gram shortlist + edit distance**")
                suggestions, shortlist = correct_by_kgram(
                    word, kgram_index, vocabulary
                )
                st.dataframe(
                    pd.DataFrame(
                        suggestions,
                        columns=["suggestion", "distance", "frequency",
                                 "jaccard"]
                    ),
                    width="stretch",
                    hide_index=True
                )
                st.caption(
                    f"Edit distance computed for {shortlist} shortlisted "
                    f"words instead of {len(vocabulary)}."
                )

            with col3:
                code, phonetic = correct_by_soundex(
                    word, soundex_index, vocabulary
                )
                st.markdown(f"**Soundex** (code `{code}`)")
                st.dataframe(
                    pd.DataFrame(
                        phonetic,
                        columns=["suggestion", "distance", "frequency"]
                    ),
                    width="stretch",
                    hide_index=True
                )

    # ----------------------------------------------
    # CORRECTED SEARCH
    # ----------------------------------------------

    with tab_search:

        noisy_query = st.text_input(
            "Query with mistakes",
            value="bondary layr on a flat plaet",
            key="noisy_query"
        )

        method = st.radio(
            "Correction method",
            ["edit", "kgram", "soundex"],
            format_func=lambda value: {
                "edit": "Edit distance",
                "kgram": "K-gram + edit distance",
                "soundex": "Soundex"
            }[value],
            horizontal=True,
            key="correction_method"
        )

        if noisy_query.strip():

            corrected, changes = correct_query(
                noisy_query, vocabulary, kgram_index, method
            )

            search_index = get_index(INDEX_CONFIG)

            before, _ = search_index.ranked_search(noisy_query, top_k=10)
            after, _ = search_index.ranked_search(corrected, top_k=10)

            st.write("**Corrections:**",
                     ", ".join(f"{a} → {b}" for a, b in changes) or "none")
            st.write("**Corrected query:**", corrected)

            left, right = st.columns(2)

            with left:
                st.markdown(f"**Original query** — {len(before)} results")
                st.dataframe(
                    pd.DataFrame([
                        {"document": doc_label(d), "score": round(s, 4)}
                        for d, s in before
                    ]),
                    width="stretch",
                    hide_index=True
                )

            with right:
                st.markdown(f"**Corrected query** — {len(after)} results")
                st.dataframe(
                    pd.DataFrame([
                        {"document": doc_label(d), "score": round(s, 4)}
                        for d, s in after
                    ]),
                    width="stretch",
                    hide_index=True
                )

    # ----------------------------------------------
    # EXPERIMENT
    # ----------------------------------------------

    with tab_experiment:

        st.write(
            "Common words from the collection are given one random error "
            "(deletion, insertion, substitution or transposition). Each "
            "method's top suggestion is checked against the original word."
        )

        samples = st.slider("Number of test words", 20, 100, 40,
                            key="tolerance_samples")

        if st.button("Run tolerance experiment", type="primary",
                     key="run_tolerance"):

            st.session_state.results["tolerance"] = pd.DataFrame(
                run_tolerance_experiment(vocabulary, kgram_index, samples)
            )

        tolerance = st.session_state.results.get("tolerance")

        if tolerance is not None:

            st.dataframe(tolerance, width="stretch", hide_index=True)

            accuracy = pd.DataFrame({
                "accuracy (%)": [
                    tolerance["edit ✓"].mean() * 100,
                    tolerance["k-gram ✓"].mean() * 100,
                    tolerance["soundex ✓"].mean() * 100
                ],
                "mean time (ms)": [
                    tolerance["edit time (ms)"].mean(),
                    tolerance["k-gram time (ms)"].mean(),
                    tolerance["soundex time (ms)"].mean()
                ]
            }, index=["Edit distance", "K-gram + edit", "Soundex"]).round(2)

            st.dataframe(accuracy, width="stretch")

            st.markdown("**Accuracy by error type (%)**")

            st.dataframe(
                (tolerance.groupby("error type")[
                    ["edit ✓", "k-gram ✓", "soundex ✓"]
                ].mean() * 100).round(1),
                width="stretch"
            )

            st.info(inferences.tolerance_inference(tolerance))


# --------------------------------------------------
# 12. EXPERIMENTAL RESULTS PAGE
# --------------------------------------------------

elif page == "Experimental Results":

    st.header("Experimental Results and Inferences")

    st.write(
        "Runs every experiment with default settings and collects the "
        "results and conclusions in one place (Section G). Results from "
        "the other pages are reused if you have already run them."
    )

    if st.button("Run all experiments", type="primary", key="run_all"):

        queries, relevant = get_evaluation_data()
        documents = st.session_state.documents
        progress = st.progress(0, text="Preprocessing ablation...")

        if queries:
            st.session_state.results["ablation"] = run_configurations(
                documents, ABLATION_CONFIGS, queries, relevant
            )
            progress.progress(30, text="Stemming vs lemmatization...")

            st.session_state.results["normalization"] = run_configurations(
                documents, NORMALIZATION_CONFIGS, queries, relevant
            )

        progress.progress(55, text="Phrase queries...")

        phrase_config = {
            "lowercase": True, "punctuation": True,
            "stopword_removal": False, "hyphen_method": "split",
            "normalization": "none"
        }
        phrase_index = get_index(phrase_config)
        log = st.session_state.results.setdefault("phrase_log", {})

        test_phrases = [
            row["phrase"]
            for row in find_false_positive_phrases(phrase_index, limit=10)
        ] + ["boundary layer", "flat plate", "heat transfer",
             "boundary layer flow"]

        for test_phrase in test_phrases:
            result = compare_phrase_search(phrase_index, test_phrase)
            log[test_phrase.lower()] = {
                "phrase": test_phrase,
                "terms": len(result["biword"]["terms"]),
                "biword results": len(result["biword"]["matches"]),
                "positional results": len(result["positional"]["matches"]),
                "false positives": len(result["false_positives"]),
                "biword time (ms)": round(result["biword"]["time_ms"], 3),
                "positional time (ms)": round(
                    result["positional"]["time_ms"], 3
                )
            }

        progress.progress(70, text="BST vs B-Tree...")

        tree_index = get_index(INDEX_CONFIG)
        query_terms = sample_query_terms(set(tree_index.vocabulary))

        for order, label in [("random", "Random"), ("sorted", "Alphabetical")]:
            trees = build_trees(tree_index.inverted_index, order, t=3)
            st.session_state.results.setdefault("trees", {})[label] = {
                "table": pd.DataFrame(run_timing_experiment(
                    trees, query_terms, documents, 200
                )),
                "bst_height": trees["bst_height"],
                "btree_height": trees["btree_height"],
                "t": 3
            }

        progress.progress(90, text="Tolerant retrieval...")

        vocabulary, kgram_index, _ = get_tolerant_structures()
        st.session_state.results["tolerance"] = pd.DataFrame(
            run_tolerance_experiment(vocabulary, kgram_index, 40)
        )

        progress.progress(100, text="Done")

    results = st.session_state.results

    if not results:
        st.info("Click **Run all experiments** to generate the results.")

    else:

        sections = [
            ("1. Which preprocessing technique improved retrieval quality?",
             results.get("ablation"),
             inferences.preprocessing_inference(results.get("ablation"))),
            ("2. Was stemming or lemmatization better for this dataset?",
             results.get("normalization"),
             inferences.normalization_inference(results.get("normalization"))),
            ("3. Which phrase query index was more accurate?",
             pd.DataFrame(results["phrase_log"].values())
             if results.get("phrase_log") else None,
             inferences.phrase_inference(
                 list(results.get("phrase_log", {}).values())
             )),
        ]

        for title, table, text in sections:

            st.subheader(title)

            if table is None:
                st.caption("Not run yet.")
                continue

            st.dataframe(table, width="stretch", hide_index=True)

            if text:
                st.markdown(text)

            st.download_button(
                "Download table (CSV)",
                table.to_csv(index=False).encode("utf-8"),
                file_name=title.split("?")[0][3:].lower()
                .replace(" ", "_")[:40] + ".csv",
                mime="text/csv",
                key=f"download_{title[:2]}"
            )

        st.subheader("4. Which tree structure was faster?")

        tree_results = results.get("trees")

        if tree_results:

            summary_rows = []

            for order_name, result in tree_results.items():

                table = result["table"]

                summary_rows.append({
                    "insertion order": order_name,
                    "BST height": result["bst_height"],
                    "B-Tree height": result["btree_height"],
                    "BST mean search (µs)":
                        round(table["BST search (µs)"].mean(), 3),
                    "B-Tree mean search (µs)":
                        round(table["B-Tree search (µs)"].mean(), 3),
                    "BST mean retrieval (µs)":
                        round(table["BST retrieval (µs)"].mean(), 3),
                    "B-Tree mean retrieval (µs)":
                        round(table["B-Tree retrieval (µs)"].mean(), 3),
                    "BST mean comparisons":
                        round(table["BST comparisons"].mean(), 1),
                    "B-Tree mean comparisons":
                        round(table["B-Tree comparisons"].mean(), 1)
                })

            st.dataframe(pd.DataFrame(summary_rows),
                         width="stretch", hide_index=True)

            with st.expander("Per-query timing tables"):
                for order_name, result in tree_results.items():
                    st.markdown(f"**{order_name} insertion**")
                    st.dataframe(result["table"], width="stretch",
                                 hide_index=True)

            st.markdown(inferences.tree_inference(tree_results))

        else:
            st.caption("Not run yet.")

        st.subheader("5. How tolerant was the retrieval model?")

        tolerance = results.get("tolerance")

        if tolerance is not None:

            st.dataframe(
                pd.DataFrame({
                    "method": ["Edit distance", "K-gram + edit", "Soundex"],
                    "accuracy (%)": [
                        round(tolerance["edit ✓"].mean() * 100, 1),
                        round(tolerance["k-gram ✓"].mean() * 100, 1),
                        round(tolerance["soundex ✓"].mean() * 100, 1)
                    ],
                    "mean time (ms)": [
                        round(tolerance["edit time (ms)"].mean(), 3),
                        round(tolerance["k-gram time (ms)"].mean(), 3),
                        round(tolerance["soundex time (ms)"].mean(), 3)
                    ]
                }),
                width="stretch",
                hide_index=True
            )

            st.markdown(inferences.tolerance_inference(tolerance))

        else:
            st.caption("Not run yet.")

        st.subheader("6. Limitations of the system")
        st.markdown(inferences.LIMITATIONS)

        st.subheader("7. How can the system be improved?")
        st.markdown(inferences.IMPROVEMENTS)
