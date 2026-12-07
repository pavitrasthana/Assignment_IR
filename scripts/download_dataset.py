
import ir_datasets
import pandas as pd

from pathlib import Path
from itertools import islice


# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = BASE_DIR / "dataset"
DOCUMENT_DIR = DATASET_DIR / "documents"

DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_SIZE = 100


def download_cranfield():

    print("Loading Cranfield dataset...")

    dataset = ir_datasets.load("cranfield")

    # --------------------------------
    # 1. Download and save documents
    # --------------------------------

    print("Exporting documents...")

    selected_docs = list(
        islice(dataset.docs_iter(), DATASET_SIZE)
    )

    metadata = []
    selected_ids = set()

    for doc in selected_docs:

        doc_id = str(doc.doc_id)
        selected_ids.add(doc_id)

        title = doc.title or ""
        text = doc.text or ""

        full_text = f"{title}\n\n{text}"

        filename = f"{doc_id}.txt"

        file_path = DOCUMENT_DIR / filename

        file_path.write_text(
            full_text,
            encoding="utf-8"
        )

        metadata.append({
            "document_id": doc_id,
            "filename": filename,
            "title": title,
            "author": doc.author,
            "word_count": len(full_text.split())
        })

    # Save metadata
    metadata_df = pd.DataFrame(metadata)

    metadata_df.to_csv(
        DATASET_DIR / "metadata.csv",
        index=False
    )

    # --------------------------------
    # 2. Export queries
    # --------------------------------

    print("Exporting queries...")

    query_data = []

    for query in dataset.queries_iter():

        query_data.append({
            "query_id": query.query_id,
            "query": query.text
        })

    queries_df = pd.DataFrame(query_data)

    queries_df.to_csv(
        DATASET_DIR / "queries.csv",
        index=False
    )

    # --------------------------------
    # 3. Export relevance judgements
    # --------------------------------

    print("Exporting relevance judgements...")

    qrel_data = []

    for qrel in dataset.qrels_iter():

        if str(qrel.doc_id) in selected_ids:

            qrel_data.append({
                "query_id": qrel.query_id,
                "document_id": qrel.doc_id,
                "relevance": qrel.relevance,
                "iteration": qrel.iteration
            })

    qrels_df = pd.DataFrame(qrel_data)

    qrels_df.to_csv(
        DATASET_DIR / "qrels.csv",
        index=False
    )

    # --------------------------------
    # 4. Display summary
    # --------------------------------

    print("\n========== DOWNLOAD COMPLETE ==========")

    print("Documents:", len(metadata_df))
    print("Queries:", len(queries_df))
    print("Relevance judgements:", len(qrels_df))

    print("\nFiles created:")

    print("dataset/documents/")
    print("dataset/metadata.csv")
    print("dataset/queries.csv")
    print("dataset/qrels.csv")

    print("\n========================================")


if __name__ == "__main__":
    download_cranfield()
