
import re
import string

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer


# --------------------------------------------------
# 1. INITIALIZE NLP RESOURCES
# --------------------------------------------------

def initialize_nltk():
    """
    Download the NLTK resources required by this module.
    NLTK downloads are performed only when a resource is missing.
    """

    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        (
            "taggers/averaged_perceptron_tagger_eng",
            "averaged_perceptron_tagger_eng"
        )
    ]

    for resource_path, download_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(download_name, quiet=True)


initialize_nltk()


# --------------------------------------------------
# 2. INITIALIZE PREPROCESSING OBJECTS
# --------------------------------------------------

STEMMER = PorterStemmer()
LEMMATIZER = WordNetLemmatizer()

STOP_WORDS = set(stopwords.words("english"))


# --------------------------------------------------
# 3. TOKENIZATION
# --------------------------------------------------

def tokenize(text):
    """
    Extract word tokens while retaining internal hyphens.
    Example: state-of-the-art remains one token initially.
    """

    return re.findall(r"\b[\w]+(?:-[\w]+)*\b", text)


# --------------------------------------------------
# 4. HYPHEN HANDLING
# --------------------------------------------------

def handle_hyphens(tokens, method="split"):
    """
    split: state-of-the-art -> state, of, the, art
    keep:  state-of-the-art remains one token
    """

    processed_tokens = []

    for token in tokens:

        if method == "split" and "-" in token:
            processed_tokens.extend(
                part for part in token.split("-") if part
            )

        else:
            processed_tokens.append(token)

    return processed_tokens


# --------------------------------------------------
# 5. WORDNET POS MAPPING
# --------------------------------------------------

def get_wordnet_pos(treebank_tag):
    """
    Convert Penn Treebank POS tags into WordNet POS tags.
    """

    if treebank_tag.startswith("J"):
        return wordnet.ADJ

    if treebank_tag.startswith("V"):
        return wordnet.VERB

    if treebank_tag.startswith("R"):
        return wordnet.ADV

    return wordnet.NOUN


# --------------------------------------------------
# 6. LEMMATIZATION
# --------------------------------------------------

def lemmatize_tokens(tokens):
    """
    Apply POS-aware WordNet lemmatization.

    If POS tagging is unavailable, fall back to
    the default noun-based lemmatization.
    """

    try:
        tagged_tokens = nltk.pos_tag(tokens)

        return [
            LEMMATIZER.lemmatize(
                token,
                get_wordnet_pos(tag)
            )
            for token, tag in tagged_tokens
        ]

    except LookupError:
        return [
            LEMMATIZER.lemmatize(token)
            for token in tokens
        ]


# --------------------------------------------------
# 7. MAIN PREPROCESSING PIPELINE
# --------------------------------------------------

def preprocess_text(
    text,
    lowercase=True,
    punctuation=True,
    stopword_removal=True,
    hyphen_method="split",
    normalization="none"
):
    """
    Apply configurable preprocessing to input text.

    normalization:
        none
        stemming
        lemmatization
    """

    if not isinstance(text, str):
        text = str(text)

    original_word_count = len(text.split())

    processed_text = text

    # Step 1: Lowercasing
    if lowercase:
        processed_text = processed_text.lower()

    # Step 2: Tokenization
    tokens = tokenize(processed_text)

    # Step 3: Hyphen handling
    tokens = handle_hyphens(
        tokens,
        method=hyphen_method
    )

    # Step 4: Punctuation removal
    if punctuation:
        cleaned_tokens = []

        for token in tokens:
            cleaned_token = token.translate(
                str.maketrans("", "", string.punctuation)
            )

            if cleaned_token:
                cleaned_tokens.append(cleaned_token)

        tokens = cleaned_tokens

    # Step 5: Stopword removal
    if stopword_removal:
        tokens_after_stopwords = [
            token for token in tokens
            if token not in STOP_WORDS
        ]
    else:
        tokens_after_stopwords = tokens.copy()

    # Step 6: Stemming or lemmatization
    if normalization == "stemming":

        final_tokens = [
            STEMMER.stem(token)
            for token in tokens_after_stopwords
        ]

    elif normalization == "lemmatization":

        final_tokens = lemmatize_tokens(
            tokens_after_stopwords
        )

    else:
        final_tokens = tokens_after_stopwords.copy()

    return {
        "original_text": text,
        "tokens": tokens,
        "tokens_after_stopwords": tokens_after_stopwords,
        "processed_tokens": final_tokens,
        "processed_text": " ".join(final_tokens),
        "original_word_count": original_word_count,
        "token_count": len(tokens),
        "final_word_count": len(final_tokens),
        "unique_terms": len(set(final_tokens))
    }


# --------------------------------------------------
# 8. STEMMING VS LEMMATIZATION COMPARISON
# --------------------------------------------------

def compare_stemming_lemmatization(text):
    """
    Process the same text using stemming and lemmatization.
    All other preprocessing settings remain identical.
    """

    common_options = {
        "lowercase": True,
        "punctuation": True,
        "stopword_removal": True,
        "hyphen_method": "split"
    }

    stemming_result = preprocess_text(
        text,
        normalization="stemming",
        **common_options
    )

    lemmatization_result = preprocess_text(
        text,
        normalization="lemmatization",
        **common_options
    )

    return {
        "stemming": stemming_result,
        "lemmatization": lemmatization_result
    }
