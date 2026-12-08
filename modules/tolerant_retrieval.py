"""
Tolerant retrieval: handling imperfect queries.

Implements:
    1. K-gram index (with $ boundary markers)
    2. Wildcard queries using the k-gram index (e.g. turb*, *flow, b*ary)
    3. Spelling correction by edit distance (Levenshtein)
    4. K-gram (Jaccard) candidate generation for faster correction
    5. Phonetic correction with Soundex

All of these work on the raw vocabulary (lowercased, not stemmed),
so that suggestions are real words a user would recognise.
"""

import fnmatch
import random
import re
import time
from collections import Counter, defaultdict


# --------------------------------------------------
# 1. RAW VOCABULARY
# --------------------------------------------------

def build_vocabulary(documents):
    """Lowercased words (letters only, length >= 2) with collection frequency."""

    counts = Counter()

    for document in documents.values():
        counts.update(
            word for word in re.findall(r"[a-z]+", document["text"].lower())
            if len(word) >= 2
        )

    return counts


# --------------------------------------------------
# 2. K-GRAM INDEX
# --------------------------------------------------

def kgrams(word, k=2):

    padded = f"${word}$"

    return {padded[i:i + k] for i in range(len(padded) - k + 1)}


class KGramIndex:

    def __init__(self, vocabulary, k=2):

        self.k = k
        self.vocabulary = vocabulary
        self.index = defaultdict(set)

        for word in vocabulary:
            for gram in kgrams(word, k):
                self.index[gram].add(word)

    # ----------------------------------------------
    # Wildcard queries
    # ----------------------------------------------

    def wildcard(self, pattern):
        """
        1. Split the pattern on '*' and add $ for the fixed start / end.
        2. Take the k-grams of each fixed piece and intersect their postings.
        3. Post-filter with the full pattern, because the k-gram
           intersection can contain false matches.
        """

        pattern = pattern.lower().strip()

        padded = f"${pattern}$"
        pieces = [piece for piece in padded.split("*") if piece]

        query_grams = set()

        for piece in pieces:
            if len(piece) >= self.k:
                query_grams.update(
                    piece[i:i + self.k]
                    for i in range(len(piece) - self.k + 1)
                )

        if query_grams:
            candidates = set.intersection(
                *(self.index.get(gram, set()) for gram in query_grams)
            )
        else:
            candidates = set(self.vocabulary)

        matches = sorted(
            word for word in candidates
            if fnmatch.fnmatchcase(word, pattern)
        )

        return {
            "kgrams": sorted(query_grams),
            "candidates": len(candidates),
            "matches": matches,
            "false_candidates": len(candidates) - len(matches)
        }

    # ----------------------------------------------
    # Candidate generation by k-gram overlap
    # ----------------------------------------------

    def jaccard_candidates(self, word, threshold=0.3):

        query_grams = kgrams(word, self.k)

        overlap = Counter()

        for gram in query_grams:
            for candidate in self.index.get(gram, ()):
                overlap[candidate] += 1

        results = []

        for candidate, shared in overlap.items():

            union = len(query_grams) + len(kgrams(candidate, self.k)) - shared
            score = shared / union

            if score >= threshold:
                results.append((candidate, score))

        results.sort(key=lambda item: item[1], reverse=True)

        return results


# --------------------------------------------------
# 3. EDIT DISTANCE
# --------------------------------------------------

def edit_distance(a, b):
    """Levenshtein distance: insertions, deletions and substitutions cost 1."""

    previous = list(range(len(b) + 1))

    for i, char_a in enumerate(a, start=1):

        current = [i]

        for j, char_b in enumerate(b, start=1):

            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (char_a != char_b)
            ))

        previous = current

    return previous[-1]


def correct_by_edit_distance(word, vocabulary, max_distance=2, top_n=5):
    """Compare against every vocabulary word (exhaustive)."""

    results = []

    for candidate in vocabulary:

        if abs(len(candidate) - len(word)) > max_distance:
            continue

        distance = edit_distance(word, candidate)

        if distance <= max_distance:
            results.append((candidate, distance, vocabulary[candidate]))

    # Closest first; ties broken by how common the word is
    results.sort(key=lambda item: (item[1], -item[2]))

    return results[:top_n]


def correct_by_kgram(word, kgram_index, vocabulary, max_distance=2,
                     threshold=0.3, top_n=5):
    """
    Use k-gram overlap to shortlist candidates, then rank the shortlist
    by edit distance. Fewer edit-distance computations than the
    exhaustive method.
    """

    shortlist = kgram_index.jaccard_candidates(word, threshold)

    results = []

    for candidate, jaccard in shortlist:

        distance = edit_distance(word, candidate)

        if distance <= max_distance:
            results.append(
                (candidate, distance, vocabulary[candidate], round(jaccard, 2))
            )

    results.sort(key=lambda item: (item[1], -item[2]))

    return results[:top_n], len(shortlist)


# --------------------------------------------------
# 4. SOUNDEX (PHONETIC CORRECTION)
# --------------------------------------------------

SOUNDEX_CODES = {
    **dict.fromkeys("bfpv", "1"),
    **dict.fromkeys("cgjkqsxz", "2"),
    **dict.fromkeys("dt", "3"),
    "l": "4",
    **dict.fromkeys("mn", "5"),
    "r": "6"
}


def soundex(word):

    word = re.sub(r"[^a-z]", "", word.lower())

    if not word:
        return ""

    first = word[0].upper()
    encoded = []
    previous = SOUNDEX_CODES.get(word[0], "")

    for char in word[1:]:

        code = SOUNDEX_CODES.get(char, "")

        if code and code != previous:
            encoded.append(code)

        # h and w do not separate letters with the same code
        if char not in "hw":
            previous = code

    return (first + "".join(encoded) + "000")[:4]


def build_soundex_index(vocabulary):

    index = defaultdict(list)

    for word in vocabulary:
        index[soundex(word)].append(word)

    return index


def correct_by_soundex(word, soundex_index, vocabulary, top_n=5):

    code = soundex(word)

    candidates = [
        (candidate, edit_distance(word, candidate), vocabulary[candidate])
        for candidate in soundex_index.get(code, [])
    ]

    candidates.sort(key=lambda item: (item[1], -item[2]))

    return code, candidates[:top_n]


# --------------------------------------------------
# 5. QUERY CORRECTION
# --------------------------------------------------

def correct_query(query, vocabulary, kgram_index, method="edit"):
    """Correct each unknown word in a query; known words are kept."""

    soundex_index = None

    if method == "soundex":
        soundex_index = build_soundex_index(vocabulary)

    corrected = []
    changes = []

    for word in re.findall(r"[a-z]+", query.lower()):

        if word in vocabulary or len(word) < 3:
            corrected.append(word)
            continue

        if method == "edit":
            suggestions = correct_by_edit_distance(word, vocabulary)
        elif method == "kgram":
            suggestions, _ = correct_by_kgram(word, kgram_index, vocabulary)
        else:
            _, suggestions = correct_by_soundex(word, soundex_index, vocabulary)

        if suggestions:
            corrected.append(suggestions[0][0])
            changes.append((word, suggestions[0][0]))
        else:
            corrected.append(word)
            changes.append((word, "(no suggestion)"))

    return " ".join(corrected), changes


# --------------------------------------------------
# 6. EXPERIMENT: HOW TOLERANT IS THE SYSTEM?
# --------------------------------------------------

def make_typo(word, rng):
    """Introduce one random error: deletion, insertion, substitution or swap."""

    letters = "abcdefghijklmnopqrstuvwxyz"
    position = rng.randrange(1, len(word))
    kind = rng.choice(["deletion", "insertion", "substitution", "transposition"])

    if kind == "deletion":
        typo = word[:position] + word[position + 1:]

    elif kind == "insertion":
        typo = word[:position] + rng.choice(letters) + word[position:]

    elif kind == "substitution":
        replacement = rng.choice([c for c in letters if c != word[position]])
        typo = word[:position] + replacement + word[position + 1:]

    else:
        position = min(position, len(word) - 2)
        typo = (
            word[:position] + word[position + 1] + word[position]
            + word[position + 2:]
        )

    return typo, kind


def run_tolerance_experiment(vocabulary, kgram_index, samples=40, seed=11):
    """
    Take common words from the collection, introduce one typo each,
    and measure how often each method recovers the original word.
    """

    rng = random.Random(seed)

    pool = [
        word for word, count in vocabulary.most_common(600)
        if len(word) >= 5 and count >= 2
    ]

    words = rng.sample(pool, min(samples, len(pool)))
    soundex_index = build_soundex_index(vocabulary)

    rows = []

    for word in words:

        typo, kind = make_typo(word, rng)

        if typo == word or typo in vocabulary:
            continue

        start = time.perf_counter()
        edit_result = correct_by_edit_distance(typo, vocabulary)
        edit_time = time.perf_counter() - start

        start = time.perf_counter()
        kgram_result, shortlist = correct_by_kgram(typo, kgram_index, vocabulary)
        kgram_time = time.perf_counter() - start

        start = time.perf_counter()
        _, soundex_result = correct_by_soundex(typo, soundex_index, vocabulary)
        soundex_time = time.perf_counter() - start

        def top(result):
            return result[0][0] if result else "-"

        rows.append({
            "original": word,
            "typo": typo,
            "error type": kind,
            "edit distance": top(edit_result),
            "k-gram + edit": top(kgram_result),
            "soundex": top(soundex_result),
            "edit ✓": top(edit_result) == word,
            "k-gram ✓": top(kgram_result) == word,
            "soundex ✓": top(soundex_result) == word,
            "edit time (ms)": round(edit_time * 1000, 3),
            "k-gram time (ms)": round(kgram_time * 1000, 3),
            "soundex time (ms)": round(soundex_time * 1000, 3),
            "k-gram shortlist": shortlist
        })

    return rows
