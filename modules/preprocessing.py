
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer


# ==================================================
# 1. INITIALIZE NLP RESOURCES
# ==================================================

def initialize_nltk():

    resources = {
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4"
    }

    for resource_path, download_name in resources.items():

        try:
            nltk.data.find(resource_path)

        except LookupError:
            nltk.download(download_name, quiet=True)


initialize_nltk()


# ==================================================
# 2. INITIALIZE PROCESSING TOOLS
# ==================================================

STOP_WORDS = set(stopwords.words("english"))

STEMMER = PorterStemmer()

LEMMATIZER = WordNetLemmatizer()


# ==================================================
# 3. TOKENIZATION
# ==================================================

def tokenize(text):

    """
    Split text into individual tokens.

    Hyphenated words remain together at this stage.
    """

    return re.findall(
        r"\b[\w]+(?:-[\w]+)*\b",
        text,
        flags=re.UNICODE
    )


# ==================================================
# 4. LOWERCASE CONVERSION
# ==================================================

def convert_to_lowercase(tokens):

    return [
        token.lower()
        for token in tokens
    ]


# ==================================================
# 5. HYPHEN HANDLING
# ==================================================

def handle_hyphens(text, method="split"):

    """
    Supported methods:

    split  : state-of-the-art -> state of the art
    remove : state-of-the-art -> stateoftheart
    keep   : state-of-the-art -> state-of-the-art
    """

    if method == "split":

        return text.replace("-", " ")

    elif method == "remove":

        return text.replace("-", "")

    elif method == "keep":

        return text

    else:

        raise ValueError(
            "Hyphen method must be split, remove or keep."
        )


# ==================================================
# 6. STOPWORD REMOVAL
# ==================================================

def remove_stopwords(tokens):

    return [
        token
        for token in tokens
        if token.lower() not in STOP_WORDS
    ]


# ==================================================
# 7. PUNCTUATION AND SPECIAL CHARACTER HANDLING
# ==================================================

def remove_punctuation(text):

    """
    Keep letters, digits, whitespace and hyphens.
    Remove punctuation and other special characters.
    """

    return re.sub(
        r"[^\w\s-]",
        " ",
        text,
        flags=re.UNICODE
    )


# ==================================================
# 8. STEMMING
# ==================================================

def apply_stemming(tokens):

    """
    Porter Stemming.

    Example:
    running -> run
    studies -> studi
    """

    return [
        STEMMER.stem(token)
        for token in tokens
    ]


# ==================================================
# 9. LEMMATIZATION
# ==================================================

def apply_lemmatization(tokens):

    """
    WordNet Lemmatization.

    Default POS is noun.

    Example:
    studies -> study
    cars -> car
    """

    return [
        LEMMATIZER.lemmatize(token)
        for token in tokens
    ]


# ==================================================
# 10. COMPLETE PREPROCESSING PIPELINE
# ==================================================

def preprocess_text(
    text,
    lowercase=True,
    punctuation=True,
    hyphen_method="split",
    stopword_removal=True,
    stemming=False,
    lemmatization=False
):

    """
    Apply selected preprocessing operations.

    Returns intermediate and final outputs.
    """

    if stemming and lemmatization:

        raise ValueError(
            "Select either stemming or lemmatization, not both."
        )

    # Step 1: Hyphen handling
    processed_text = handle_hyphens(
        text,
        hyphen_method
    )

    # Step 2: Punctuation removal
    if punctuation:

        processed_text = remove_punctuation(
            processed_text
        )

    # Step 3: Tokenization
    tokens = tokenize(processed_text)

    # Step 4: Lowercase conversion
    if lowercase:

        tokens = convert_to_lowercase(tokens)

    tokens_after_lowercase = tokens.copy()

    # Step 5: Stopword removal
    if stopword_removal:

        tokens = remove_stopwords(tokens)

    tokens_after_stopwords = tokens.copy()

    # Step 6: Stemming or lemmatization
    if stemming:

        tokens = apply_stemming(tokens)

    elif lemmatization:

        tokens = apply_lemmatization(tokens)

    return {

        "original_text": text,

        "tokens": tokens_after_lowercase,

        "tokens_after_stopwords": tokens_after_stopwords,

        "processed_tokens": tokens,

        "processed_text": " ".join(tokens),

        "original_word_count": len(text.split()),

        "token_count": len(tokens_after_lowercase),

        "final_word_count": len(tokens),

        "unique_terms": len(set(tokens))

    }


# ==================================================
# 11. STEMMING VS LEMMATIZATION COMPARISON
# ==================================================

def compare_stemming_lemmatization(text):

    """
    Process identical text using both techniques.
    Common preprocessing is applied to both.
    """

    common_options = {

        "lowercase": True,

        "punctuation": True,

        "hyphen_method": "split",

        "stopword_removal": True

    }

    stemming_result = preprocess_text(
        text,
        **common_options,
        stemming=True
    )

    lemmatization_result = preprocess_text(
        text,
        **common_options,
        lemmatization=True
    )

    return {

        "stemming": stemming_result,

        "lemmatization": lemmatization_result

    }
