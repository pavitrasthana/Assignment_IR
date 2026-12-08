"""
Index construction and query processing.

Builds, from the preprocessed document collection:
    - an inverted index      term -> sorted list of document IDs
    - a positional index     term -> {doc_id: [positions]}
    - a biword index         "term1 term2" -> sorted list of document IDs

and supports Boolean (AND / OR / NOT) and ranked (TF-IDF cosine) retrieval.
"""

import math
import re
import time
from collections import Counter, defaultdict

from modules.preprocessing import preprocess_text


# --------------------------------------------------
# 1. PREPROCESSING CONFIGURATION
# --------------------------------------------------

DEFAULT_CONFIG = {
    "lowercase": True,
    "punctuation": True,
    "stopword_removal": True,
    "hyphen_method": "split",
    "normalization": "stemming"
}


def config_key(config):
    """Hashable key for caching indexes per preprocessing configuration."""

    return tuple(sorted(config.items()))


def preprocess_query(query, config):
    """Apply exactly the same preprocessing to a query as to documents."""

    return preprocess_text(query, **config)


# --------------------------------------------------
# 2. INDEX CONSTRUCTION
# --------------------------------------------------

class IRIndex:
    """
    Holds every index built over one document collection
    with one preprocessing configuration.
    """

    def __init__(self, documents, config=None):

        self.config = dict(config or DEFAULT_CONFIG)

        self.documents = documents
        self.doc_ids = list(documents.keys())

        self.doc_tokens = {}
        self.inverted_index = defaultdict(set)
        self.positional_index = defaultdict(lambda: defaultdict(list))
        self.biword_index = defaultdict(set)
        self.term_frequencies = {}

        start = time.perf_counter()

        for doc_id, document in documents.items():

            result = preprocess_text(document["text"], **self.config)
            tokens = result["processed_tokens"]

            self.doc_tokens[doc_id] = tokens
            self.term_frequencies[doc_id] = Counter(tokens)

            for position, term in enumerate(tokens):

                self.inverted_index[term].add(doc_id)
                self.positional_index[term][doc_id].append(position)

            for first, second in zip(tokens, tokens[1:]):

                self.biword_index[f"{first} {second}"].add(doc_id)

        self.build_time = time.perf_counter() - start

        order = {doc_id: i for i, doc_id in enumerate(self.doc_ids)}

        self.inverted_index = {
            term: sorted(postings, key=order.get)
            for term, postings in self.inverted_index.items()
        }

        self.biword_index = {
            biword: sorted(postings, key=order.get)
            for biword, postings in self.biword_index.items()
        }

        self.positional_index = {
            term: dict(postings)
            for term, postings in self.positional_index.items()
        }

        self._compute_tfidf()

    # ----------------------------------------------
    # TF-IDF weights for ranked retrieval
    # ----------------------------------------------

    def _compute_tfidf(self):

        n_docs = len(self.doc_ids)

        self.idf = {
            term: math.log10(n_docs / len(postings))
            for term, postings in self.inverted_index.items()
        }

        self.doc_vectors = {}
        self.doc_norms = {}

        for doc_id, counts in self.term_frequencies.items():

            vector = {
                term: (1 + math.log10(tf)) * self.idf[term]
                for term, tf in counts.items()
            }

            self.doc_vectors[doc_id] = vector
            self.doc_norms[doc_id] = math.sqrt(
                sum(weight * weight for weight in vector.values())
            ) or 1.0

    # ----------------------------------------------
    # Summary helpers
    # ----------------------------------------------

    @property
    def vocabulary(self):

        return sorted(self.inverted_index.keys())

    def stats(self):

        total_tokens = sum(len(t) for t in self.doc_tokens.values())

        return {
            "documents": len(self.doc_ids),
            "total_tokens": total_tokens,
            "vocabulary_size": len(self.inverted_index),
            "biwords": len(self.biword_index),
            "positional_entries": sum(
                len(positions)
                for postings in self.positional_index.values()
                for positions in postings.values()
            ),
            "build_time_ms": self.build_time * 1000
        }

    # ----------------------------------------------
    # Ranked retrieval: TF-IDF cosine similarity
    # ----------------------------------------------

    def ranked_search(self, query, top_k=10):

        query_terms = preprocess_query(query, self.config)["processed_tokens"]
        query_counts = Counter(
            term for term in query_terms if term in self.inverted_index
        )

        if not query_counts:
            return [], query_terms

        query_vector = {
            term: (1 + math.log10(tf)) * self.idf[term]
            for term, tf in query_counts.items()
        }

        query_norm = math.sqrt(
            sum(w * w for w in query_vector.values())
        ) or 1.0

        scores = defaultdict(float)

        for term, query_weight in query_vector.items():
            for doc_id in self.inverted_index[term]:
                scores[doc_id] += query_weight * self.doc_vectors[doc_id][term]

        ranked = sorted(
            (
                (doc_id, score / (self.doc_norms[doc_id] * query_norm))
                for doc_id, score in scores.items()
            ),
            key=lambda item: item[1],
            reverse=True
        )

        return ranked[:top_k], query_terms

    # ----------------------------------------------
    # Boolean retrieval: AND / OR / NOT
    # ----------------------------------------------

    def boolean_search(self, query):
        """
        Evaluate a Boolean query left to right.

        Examples:
            wing AND slipstream
            boundary OR layer
            flow AND NOT turbulent
        Terms without an operator between them are joined with AND.
        Parentheses are ignored; operators apply left to right.
        """

        raw_tokens = re.findall(r"[^\s()]+", query)

        operators = {"AND", "OR", "NOT"}
        steps = []

        result = None
        pending_operator = "AND"
        negate = False

        for raw in raw_tokens:

            if raw in operators:

                if raw == "NOT":
                    negate = True
                else:
                    pending_operator = raw

                continue

            processed = preprocess_query(raw, self.config)["processed_tokens"]

            if not processed:
                steps.append({
                    "query word": raw,
                    "index term": "(removed by preprocessing)",
                    "postings": None
                })
                continue

            term = processed[0]
            postings = set(self.inverted_index.get(term, []))

            steps.append({
                "query word": raw,
                "index term": ("NOT " if negate else "") + term,
                "postings": len(postings)
            })

            if negate:
                postings = set(self.doc_ids) - postings
                negate = False

            if result is None:
                result = postings
            elif pending_operator == "AND":
                result &= postings
            else:
                result |= postings

            pending_operator = "AND"

        order = {doc_id: i for i, doc_id in enumerate(self.doc_ids)}
        matches = sorted(result or [], key=order.get)

        return matches, steps

    # ----------------------------------------------
    # Snippet for displaying results
    # ----------------------------------------------

    def snippet(self, doc_id, length=220):

        text = " ".join(self.documents[doc_id]["text"].split())

        return text[:length] + ("..." if len(text) > length else "")
