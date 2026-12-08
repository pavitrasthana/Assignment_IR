"""
Retrieval-quality evaluation using the Cranfield queries and
relevance judgements (qrels).

For each preprocessing configuration we build an index, run every
Cranfield query that has at least one relevant document in our
collection, and compute standard IR measures:

    P@5, P@10       precision in the top 5 / 10 results
    R@10            recall in the top 10 results
    MAP             mean average precision over the full ranking
    MRR             mean reciprocal rank of the first relevant result

These numbers support the stemming-vs-lemmatization decision and the
"which preprocessing step improved retrieval quality" question.
"""

import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

from modules.indexing import IRIndex


# --------------------------------------------------
# 1. LOAD QUERIES AND RELEVANCE JUDGEMENTS
# --------------------------------------------------

def load_evaluation_data(dataset_dir, doc_ids):

    dataset_dir = Path(dataset_dir)

    queries_file = dataset_dir / "queries.csv"
    qrels_file = dataset_dir / "qrels.csv"

    if not queries_file.exists() or not qrels_file.exists():
        return None, None

    queries = pd.read_csv(queries_file, dtype=str)
    qrels = pd.read_csv(qrels_file, dtype=str)

    qrels["relevance"] = pd.to_numeric(qrels["relevance"], errors="coerce").fillna(0)
    qrels = qrels[
        (qrels["relevance"] > 0)
        & (qrels["document_id"].isin(doc_ids))
    ]

    relevant = defaultdict(set)

    for row in qrels.itertuples():
        relevant[row.query_id].add(row.document_id)

    queries = queries[queries["query_id"].isin(relevant.keys())]

    return dict(zip(queries["query_id"], queries["query"])), dict(relevant)


# --------------------------------------------------
# 2. METRICS
# --------------------------------------------------

def precision_at_k(ranking, relevant, k):

    return sum(doc in relevant for doc in ranking[:k]) / k if k > 0 else 0.0


def recall_at_k(ranking, relevant, k):

    return sum(doc in relevant for doc in ranking[:k]) / len(relevant) if relevant else 0.0


def average_precision(ranking, relevant):

    hits = 0
    total = 0.0

    for rank, doc in enumerate(ranking, start=1):
        if doc in relevant:
            hits += 1
            total += hits / rank

    return total / len(relevant) if relevant else 0.0


def reciprocal_rank(ranking, relevant):

    for rank, doc in enumerate(ranking, start=1):
        if doc in relevant:
            return 1 / rank

    return 0.0


# --------------------------------------------------
# 3. EVALUATE ONE CONFIGURATION
# --------------------------------------------------

def evaluate_index(index, queries, relevant):

    per_query = []

    for query_id, query in queries.items():

        ranking = [
            doc_id for doc_id, _ in
            index.ranked_search(query, top_k=len(index.doc_ids))[0]
        ]

        rel = relevant[query_id]

        per_query.append({
            "query_id": query_id,
            "P@5": precision_at_k(ranking, rel, 5),
            "P@10": precision_at_k(ranking, rel, 10),
            "R@10": recall_at_k(ranking, rel, 10),
            "AP": average_precision(ranking, rel),
            "RR": reciprocal_rank(ranking, rel)
        })

    frame = pd.DataFrame(per_query)
    if frame.empty:
        return {"P@5": 0.0, "P@10": 0.0, "R@10": 0.0, "MAP": 0.0, "MRR": 0.0}, frame

    return {
        "P@5": frame["P@5"].mean(),
        "P@10": frame["P@10"].mean(),
        "R@10": frame["R@10"].mean(),
        "MAP": frame["AP"].mean(),
        "MRR": frame["RR"].mean()
    }, frame


# --------------------------------------------------
# 4. EXPERIMENTS
# --------------------------------------------------

BASE = {
    "lowercase": True,
    "punctuation": True,
    "stopword_removal": True,
    "hyphen_method": "split",
    "normalization": "none"
}

NORMALIZATION_CONFIGS = {
    "No normalization": {**BASE, "normalization": "none"},
    "Stemming (Porter)": {**BASE, "normalization": "stemming"},
    "Lemmatization (WordNet)": {**BASE, "normalization": "lemmatization"}
}

# Each row adds or changes one preprocessing step,
# so its effect on retrieval quality can be isolated.
ABLATION_CONFIGS = {
    "1. Tokenization only": {
        "lowercase": False, "punctuation": True, "stopword_removal": False,
        "hyphen_method": "keep", "normalization": "none"
    },
    "2. + Lowercasing": {
        "lowercase": True, "punctuation": True, "stopword_removal": False,
        "hyphen_method": "keep", "normalization": "none"
    },
    "3. + Hyphen splitting": {
        "lowercase": True, "punctuation": True, "stopword_removal": False,
        "hyphen_method": "split", "normalization": "none"
    },
    "4. + Stop word removal": {
        "lowercase": True, "punctuation": True, "stopword_removal": True,
        "hyphen_method": "split", "normalization": "none"
    },
    "5. + Stemming": {
        "lowercase": True, "punctuation": True, "stopword_removal": True,
        "hyphen_method": "split", "normalization": "stemming"
    },
    "5. + Lemmatization (instead)": {
        "lowercase": True, "punctuation": True, "stopword_removal": True,
        "hyphen_method": "split", "normalization": "lemmatization"
    }
}


def run_configurations(documents, configs, queries, relevant):

    rows = []

    for name, config in configs.items():

        start = time.perf_counter()
        index = IRIndex(documents, config)
        build_time = time.perf_counter() - start

        metrics, _ = evaluate_index(index, queries, relevant)

        rows.append({
            "configuration": name,
            "vocabulary": len(index.inverted_index),
            "index build (s)": round(build_time, 2),
            **{metric: round(value, 4) for metric, value in metrics.items()}
        })

    return pd.DataFrame(rows)
