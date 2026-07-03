"""
Text Preprocessing Module
Provides reusable functions to clean and preprocess raw text data for NLP tasks.
"""

import re
import string
from typing import Set, Union
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Auto-download NLTK dependencies to ensure seamless execution on new systems
for resource in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

# Initialize Lemmatizer and Stopwords list
_lemmatizer = WordNetLemmatizer()
try:
    _stopwords_set: Set[str] = set(stopwords.words("english"))
except Exception:
    # Fallback in case NLTK downloading is blocked/offline
    _stopwords_set = {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
        "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
        "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
        "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
        "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
        "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
        "at", "by", "for", "with", "about", "against", "between", "into", "through",
        "during", "before", "after", "above", "below", "to", "from", "up", "down",
        "in", "out", "on", "off", "over", "under", "again", "further", "then",
        "once", "here", "there", "when", "where", "why", "how", "all", "any",
        "both", "each", "few", "more", "most", "other", "some", "such", "no",
        "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s",
        "t", "can", "will", "just", "don", "should", "now"
    }


def preprocess_text(text: Union[str, float, None]) -> str:
    """
    Cleans and preprocesses a raw text string.
    
    Processing Steps:
    1. Removes HTML tags and markup.
    2. Removes URLs and hyperlinks.
    3. Removes emojis (SMP Unicode range).
    4. Converts text to lowercase.
    5. Removes punctuation and special characters.
    6. Removes numbers.
    7. Tokenizes and filters out English stopwords.
    8. Performs WordNet Lemmatization.
    9. Collapses multiple spaces into a single whitespace.

    Args:
        text (Union[str, float, None]): Raw text to clean.

    Returns:
        str: Preprocessed, tokenized, and lemmatized space-separated string.
    """
    if pd.isna(text) or not isinstance(text, str):
        return ""

    # 1. Remove HTML tags
    cleaned = re.sub(r"<[^>]*>", " ", text)

    # 2. Remove URLs
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)

    # 3. Remove Emojis (Supplementary Multilingual Plane Unicode characters)
    cleaned = re.sub(r"[\U00010000-\U0010ffff]", " ", cleaned)

    # 4. Lowercase the text
    cleaned = cleaned.lower()

    # 5. Remove numbers
    cleaned = re.sub(r"\d+", " ", cleaned)

    # 6. Remove punctuation
    # Replaces punctuation characters with spaces to avoid joining adjacent words
    punctuation_regex = re.compile(f"[{re.escape(string.punctuation)}]")
    cleaned = punctuation_regex.sub(" ", cleaned)

    # 7. Tokenize and clean whitespace
    words = cleaned.split()

    # 8. Remove stopwords and Lemmatize
    cleaned_words = []
    for word in words:
        if word not in _stopwords_set and len(word) > 1:
            lemmatized = _lemmatizer.lemmatize(word)
            cleaned_words.append(lemmatized)

    # 9. Rejoin and clean extra whitespace
    return " ".join(cleaned_words)
