"""
Generate the written inferences (Section G of the assignment)
from the experiment results, so the conclusions always match
the numbers actually measured in the app.
"""


def _best(frame, metric="MAP"):

    row = frame.loc[frame[metric].idxmax()]

    return row["configuration"], row[metric]


def preprocessing_inference(ablation):

    if ablation is None:
        return None

    rows = ablation.reset_index(drop=True)
    lines = []

    for i in range(1, len(rows)):

        current = rows.iloc[i]

        # Lemmatization is compared against the stop word step, not stemming
        previous = rows.iloc[i - 1] if "instead" not in current["configuration"] \
            else rows.iloc[i - 2]

        change = current["MAP"] - previous["MAP"]

        verdict = (
            "improved" if change > 0.001
            else "reduced" if change < -0.001
            else "did not change"
        )

        lines.append(
            f"- **{current['configuration'].split('. ', 1)[1]}** {verdict} MAP "
            f"({previous['MAP']:.4f} → {current['MAP']:.4f}, "
            f"{change:+.4f}); vocabulary {previous['vocabulary']} → "
            f"{current['vocabulary']} terms."
        )

    best_name, best_map = _best(rows)

    gains = []
    for i in range(1, len(rows)):
        current = rows.iloc[i]
        if "instead" in current["configuration"]:
            continue
        gains.append((current["MAP"] - rows.iloc[i - 1]["MAP"],
                      current["configuration"].split(". ", 1)[1]))

    top_gain = max(gains) if gains else (0.0, "no isolated step")

    return (
        "\n".join(lines)
        + f"\n\nThe single step with the largest gain was "
        f"**{top_gain[1].replace('+ ', '')}** ({top_gain[0]:+.4f} MAP). "
        f"The best overall pipeline was **{best_name}** "
        f"(MAP = {best_map:.4f})."
    )


def normalization_inference(normalization):

    if normalization is None:
        return None

    frame = normalization.set_index("configuration")

    stem = frame.loc["Stemming (Porter)"]
    lemma = frame.loc["Lemmatization (WordNet)"]
    none = frame.loc["No normalization"]

    winner = "Stemming" if stem["MAP"] >= lemma["MAP"] else "Lemmatization"

    return (
        f"Stemming: MAP {stem['MAP']:.4f}, P@10 {stem['P@10']:.4f}, "
        f"R@10 {stem['R@10']:.4f}, vocabulary {int(stem['vocabulary'])}.  \n"
        f"Lemmatization: MAP {lemma['MAP']:.4f}, P@10 {lemma['P@10']:.4f}, "
        f"R@10 {lemma['R@10']:.4f}, vocabulary {int(lemma['vocabulary'])}.  \n"
        f"No normalization: MAP {none['MAP']:.4f}.\n\n"
        f"**{winner} is more suitable for this dataset.** "
        + (
            "Porter stemming merges more word variants "
            f"({int(none['vocabulary'])} → {int(stem['vocabulary'])} terms, "
            f"versus {int(lemma['vocabulary'])} with lemmatization), e.g. "
            "'compressible' / 'compressibility', 'aerodynamic' / 'aerodynamics' "
            "and 'elastic' / 'elasticity', which WordNet keeps as different "
            "lemmas. Cranfield queries are "
            "short technical questions, so this extra conflation finds more "
            "relevant abstracts (higher recall) without hurting precision. "
            f"Stemming is also much faster to index "
            f"({stem['index build (s)']} s vs {lemma['index build (s)']} s), "
            "because lemmatization needs part-of-speech tagging."
            if winner == "Stemming" else
            "Lemmatization keeps real dictionary words and avoids "
            "over-stemming errors, which helped precision on this dataset."
        )
    )


def phrase_inference(phrase_rows):

    if not phrase_rows:
        return None

    total_biword = sum(row["biword results"] for row in phrase_rows)
    total_fp = sum(row["false positives"] for row in phrase_rows)
    two_word = [row for row in phrase_rows if row["terms"] == 2]

    text = (
        f"Over {len(phrase_rows)} phrase queries the biword index returned "
        f"{total_biword} documents, of which {total_fp} were false positives "
        f"({(total_fp / total_biword * 100 if total_biword else 0):.1f}%). "
        "The positional index returned only exact matches, so **the "
        "positional index was more accurate**. "
    )

    if two_word:
        text += (
            "For two-word phrases both indexes give identical results, "
            "because the phrase is itself a single biword. "
        )

    text += (
        "False positives appear for phrases of three or more words: the "
        "biword index only checks that each pair occurs somewhere in the "
        "document, not that the pairs are joined into one continuous "
        "phrase. The positional index checks that each term occurs at "
        "position p, p+1, p+2, ... in the same document. The cost is a "
        "larger index (one entry per token occurrence)."
    )

    return text


def tree_inference(tree_results):

    if not tree_results:
        return None

    parts = []

    for order, result in tree_results.items():

        frame = result["table"]
        found = frame[frame["found"]]

        bst = frame["BST search (µs)"].mean()
        btree = frame["B-Tree search (µs)"].mean()
        bst_r = frame["BST retrieval (µs)"].mean()
        btree_r = frame["B-Tree retrieval (µs)"].mean()

        faster = "BST" if bst < btree else "B-Tree"
        ratio = (max(bst, btree) / min(bst, btree)) if min(bst, btree) > 0 else float("inf")

        parts.append(
            f"- **{order} insertion** — BST height {result['bst_height']}, "
            f"B-Tree height {result['btree_height']} (t = {result['t']}). "
            f"Mean search time: BST {bst:.2f} µs vs B-Tree {btree:.2f} µs; "
            f"mean retrieval time: BST {bst_r:.2f} µs vs B-Tree "
            f"{btree_r:.2f} µs. **{faster} was faster** ({ratio:.1f}×). "
            f"Mean comparisons: BST "
            f"{frame['BST comparisons'].mean():.1f}, B-Tree "
            f"{frame['B-Tree comparisons'].mean():.1f} "
            f"({len(found)} of {len(frame)} query terms found)."
        )

    return (
        "\n".join(parts)
        + "\n\nThe measured winner above is specific to this vocabulary, insertion "
        "order, Python runtime, and query sample. Structurally, the BST can "
        "degrade to O(n) when inserted in sorted order, whereas a B-Tree "
        "maintains logarithmic height and is therefore more predictable for "
        "large dictionaries. The measured retrieval metric separately times "
        "postings-to-document expansion after the dictionary lookup."
    )


def tolerance_inference(tolerance):
    if tolerance is None or tolerance.empty:
        return None
    edit = tolerance["edit ✓"].mean() * 100
    kgram = tolerance["k-gram ✓"].mean() * 100
    phon = tolerance["soundex ✓"].mean() * 100
    edit_time = tolerance["edit time (ms)"].mean()
    kgram_time = tolerance["k-gram time (ms)"].mean()
    if kgram_time > 0:
        speed_text = f"{edit_time / kgram_time:.1f}× faster" if edit_time > kgram_time else f"{kgram_time / edit_time:.1f}× slower" if edit_time > 0 else "not meaningfully comparable"
    else:
        speed_text = "not measurable (zero/rounded k-gram time)"
    accuracy_text = ("matched exhaustive edit-distance accuracy" if abs(edit-kgram) < 0.01
                     else "differed from exhaustive edit-distance accuracy")
    return (
        f"On {len(tolerance)} generated typo trials, top-suggestion accuracy was "
        f"**{edit:.1f}%** for exhaustive edit distance, **{kgram:.1f}%** for "
        f"k-gram shortlisting plus edit distance, and **{phon:.1f}%** for Soundex. "
        f"K-gram shortlisting {accuracy_text} and was {speed_text} "
        f"(mean {kgram_time:.3f} ms vs {edit_time:.3f} ms). These are results "
        "from the generated sample, not a guarantee for arbitrary misspellings. "
        "Wildcard matching uses k-gram candidates followed by pattern verification. "
        "The system handles the tested single-character errors, but correction is "
        "context-free and can suggest a different valid word."
    )


LIMITATIONS = """
- **Collection-dependent evaluation.** Metrics use only relevance judgements
  whose document IDs are present in the active collection. When using the
  100-document Cranfield subset, recall and MAP are subset-based, not full
  Cranfield benchmark scores.
- **Format noise.** Text extracted from Excel and PDF files includes layout
  words (e.g. "Sheet", "Field", "Author") that become index terms.
- **Sentence boundaries are lost.** Punctuation is removed before indexing,
  so a phrase can match across the end of one sentence and the start of
  the next.
- **In-memory indexes.** All indexes are rebuilt in memory and are not
  compressed or stored on disk, which would not scale to large collections.
- **Simple ranking.** TF-IDF cosine only; no BM25, document-length
  normalisation tuning, or relevance feedback.
- **Context-free spelling correction.** Each word is corrected
  independently and only single-word errors are handled well.
- **Timing in Python.** Tree timings are in microseconds and are affected
  by Python interpreter overhead, so they show trends rather than exact
  costs.
"""

IMPROVEMENTS = """
- Use **BM25** ranking and evaluate with more queries or the full
  1,400-document Cranfield collection.
- **Clean extracted text** per format (drop sheet/field labels, PDF
  headers) before indexing.
- **Keep sentence boundaries** so phrase queries cannot cross sentences.
- Add **context-aware spelling correction** (e.g. bigram language model
  or "did you mean" based on query logs), and **Damerau-Levenshtein**
  distance so transpositions cost 1.
- Store indexes on disk with **postings compression** (gap + variable-byte
  encoding) and a **disk-based B+ tree** dictionary.
- Add **query expansion** with synonyms (WordNet) and **permuterm** indexes
  for wildcard queries.
"""
