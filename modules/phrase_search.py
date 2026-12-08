"""
Phrase query processing with a biword index and a positional index.

Biword index:
    The phrase "a b c" is split into biwords "a b" and "b c" and the
    postings lists are intersected. A document that contains "a b" and
    "b c" in different places, but never "a b c", is still returned,
    so biword search can give FALSE POSITIVES for phrases of 3+ words.

Positional index:
    Stores the position of each term in each document, so the search
    can check that the terms occur one directly after another.
    This gives exact phrase matches.
"""

import time
from collections import defaultdict

from modules.indexing import preprocess_query
from modules.preprocessing import STOP_WORDS


# --------------------------------------------------
# 1. PHRASE QUERY TERMS
# --------------------------------------------------

def phrase_terms(index, phrase):

    return preprocess_query(phrase, index.config)["processed_tokens"]


# --------------------------------------------------
# 2. BIWORD SEARCH
# --------------------------------------------------

def biword_search(index, phrase):

    start = time.perf_counter()

    terms = phrase_terms(index, phrase)

    if len(terms) == 1:
        matches = list(index.inverted_index.get(terms[0], []))
        biwords = []

    else:
        biwords = [
            f"{first} {second}"
            for first, second in zip(terms, terms[1:])
        ]

        result = None

        for biword in biwords:

            postings = set(index.biword_index.get(biword, []))
            result = postings if result is None else result & postings

        matches = sorted(result or [], key=index.doc_ids.index)

    elapsed = time.perf_counter() - start

    return {
        "terms": terms,
        "biwords": biwords,
        "postings": {
            biword: index.biword_index.get(biword, [])
            for biword in biwords
        },
        "matches": matches,
        "time_ms": elapsed * 1000
    }


# --------------------------------------------------
# 3. POSITIONAL SEARCH
# --------------------------------------------------

def positional_search(index, phrase):

    start = time.perf_counter()

    terms = phrase_terms(index, phrase)

    matches = {}

    if terms and all(term in index.positional_index for term in terms):

        candidate_docs = set(index.positional_index[terms[0]])

        for term in terms[1:]:
            candidate_docs &= set(index.positional_index[term])

        for doc_id in candidate_docs:

            start_positions = index.positional_index[terms[0]][doc_id]

            following = [
                set(index.positional_index[term][doc_id])
                for term in terms[1:]
            ]

            hits = [
                position for position in start_positions
                if all(
                    position + offset + 1 in positions
                    for offset, positions in enumerate(following)
                )
            ]

            if hits:
                matches[doc_id] = hits

    elapsed = time.perf_counter() - start

    ordered = sorted(matches, key=index.doc_ids.index)

    return {
        "terms": terms,
        "postings": {
            term: index.positional_index.get(term, {})
            for term in terms
        },
        "matches": ordered,
        "match_positions": matches,
        "time_ms": elapsed * 1000
    }


# --------------------------------------------------
# 4. COMPARISON
# --------------------------------------------------

def compare_phrase_search(index, phrase):

    biword = biword_search(index, phrase)
    positional = positional_search(index, phrase)

    biword_set = set(biword["matches"])
    positional_set = set(positional["matches"])

    return {
        "phrase": phrase,
        "biword": biword,
        "positional": positional,
        "false_positives": sorted(
            biword_set - positional_set,
            key=index.doc_ids.index
        ),
        "precision_biword": (
            len(biword_set & positional_set) / len(biword_set)
            if biword_set else None
        )
    }


# --------------------------------------------------
# 5. FIND PHRASES THAT EXPOSE BIWORD FALSE POSITIVES
# --------------------------------------------------

def find_false_positive_phrases(index, limit=10):
    """
    Look for three-term phrases "a b c" where some document contains the
    biwords "a b" and "b c" but never the full phrase. Running these
    phrases shows biword false positives on real data.
    """

    candidates = defaultdict(set)

    for doc_id, tokens in index.doc_tokens.items():

        left = defaultdict(set)
        right = defaultdict(set)
        trigrams = set()

        for i, term in enumerate(tokens):

            if i > 0:
                left[term].add(tokens[i - 1])

            if i < len(tokens) - 1:
                right[term].add(tokens[i + 1])

            if i < len(tokens) - 2:
                trigrams.add(tuple(tokens[i:i + 3]))

        for middle in left:
            for first in left[middle]:
                for last in right.get(middle, ()):

                    if len({first, middle, last}) < 3:
                        continue

                    # Content-word phrases make clearer examples
                    if first in STOP_WORDS or last in STOP_WORDS:
                        continue

                    if (first, middle, last) not in trigrams:
                        candidates[(first, middle, last)].add(doc_id)

    examples = []

    for phrase_tuple, docs in candidates.items():

        phrase = " ".join(phrase_tuple)
        actual = positional_search(index, phrase)["matches"]

        examples.append({
            "phrase": phrase,
            "biword_matches": len(docs) + len(actual),
            "true_matches": len(actual),
            "false_positives": len(docs)
        })

    # Prefer phrases that also occur correctly somewhere, made of
    # content words only, with the most false positives
    examples.sort(
        key=lambda row: (
            row["true_matches"] > 0,
            not any(word in STOP_WORDS for word in row["phrase"].split()),
            row["false_positives"]
        ),
        reverse=True
    )

    return examples[:limit]
