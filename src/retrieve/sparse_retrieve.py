import json
import os
import pickle
import nltk
from collections import defaultdict
from rank_bm25 import BM25Okapi
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import string
import re

# Download required NLTK data
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab")

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

# Initialize NLTK components
stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))


def preprocess_text(text):
    """
    Preprocess text for BM25 indexing.

    Args:
        text: Input text to preprocess

    Returns:
        List of processed tokens
    """
    # Convert to lowercase
    text = text.lower()

    # Remove comments and special Solidity syntax
    text = re.sub(r"///.*?\n", " ", text)  # Remove triple slash comments
    text = re.sub(r"//.*?\n", " ", text)  # Remove double slash comments
    # Remove block comments
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)

    # Remove special characters but keep alphanumeric and some symbols
    text = re.sub(r"[^\w\s]", " ", text)

    # Tokenize
    tokens = word_tokenize(text)

    # Remove stopwords, punctuation, and very short tokens
    tokens = [
        token
        for token in tokens
        if token not in stop_words
        and token not in string.punctuation
        and len(token) > 2
    ]

    # Stem tokens
    tokens = [stemmer.stem(token) for token in tokens]

    return tokens


def load_or_create_index(embedding_input_path: str):
    embedding_filename = os.path.splitext(os.path.basename(embedding_input_path))[0]
    output_dir = os.path.join("out", embedding_filename)
    os.makedirs(output_dir, exist_ok=True)
    index_path = os.path.join(output_dir, "sparse_index.pkl")

    if not os.path.exists(index_path):
        print("Creating sparse retrieval index...")

        with open(embedding_input_path, "r", encoding="utf-8") as f:
            entries = json.load(f)

        by_category = defaultdict(list)
        for entry in entries:
            category = entry["metadata"]["category"]
            by_category[category].append(entry)

        index = {}
        for category, items in by_category.items():
            print(f"Processing category: {category}")

            # Preprocess all texts
            tokenized_texts = []
            metadatas = []
            original_texts = []

            for item in items:
                tokens = preprocess_text(item["text"])
                if tokens:  # Only add if we have tokens after preprocessing
                    tokenized_texts.append(tokens)
                    metadatas.append(item["metadata"])
                    original_texts.append(item["text"])

            if tokenized_texts:
                # Create BM25 index for this category
                bm25 = BM25Okapi(tokenized_texts)

                index[category] = {
                    "bm25": bm25,
                    "texts": original_texts,
                    "metadatas": metadatas,
                    "tokenized_texts": tokenized_texts,
                }
            else:
                print(f"Warning: No valid tokens found for category {category}")

        # Save the index
        with open(index_path, "wb") as f:
            pickle.dump(index, f)

        print(f"Sparse retrieval index created and saved to {index_path}!")

    return index_path


def search(query: str, embedding_input_path: str, top_k: int = 5, category: str = None):
    """
    Search using BM25 sparse retrieval.

    Args:
        query: The search query string
        embedding_input_path: Path to the embedding input file
        top_k: Number of top results to return
        category: The category to search in

    Returns:
        List of search results with scores
    """
    # Load or create the index
    index_path = load_or_create_index(embedding_input_path)
    with open(index_path, "rb") as f:
        index = pickle.load(f)

    if category not in index:
        raise ValueError(f"Category '{category}' not found in retrieval index.")

    data = index[category]
    bm25 = data["bm25"]

    # Preprocess the query
    query_tokens = preprocess_text(query)

    if not query_tokens:
        return []

    # Get BM25 scores
    scores = bm25.get_scores(query_tokens)

    # Get top-k indices
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[
        :top_k
    ]

    results = []
    for idx in top_indices:
        if scores[idx] > 0:  # Only include results with positive scores
            results.append(
                {
                    "score": scores[idx],
                    "text": data["texts"][idx],
                    "metadata": data["metadatas"][idx],
                }
            )

    return results


def search_all_categories(
    query: str, embedding_input_path: str, top_k: int = 3, min_similarity: float = 0.0
):
    """
    Search across all categories using BM25 sparse retrieval.

    Args:
        query: The search query string
        embedding_input_path: Path to the embedding input file
        top_k: Number of top results to return per category
        min_similarity: Minimum BM25 score threshold

    Returns:
        Dictionary with categories as keys and filtered results as values
    """
    categories = [
        "function",
        "modifier",
        "stateVariable",
        "struct",
        "event",
        "enum",
        "error",
    ]
    results = {}

    for category in categories:
        try:
            hits = search(query, embedding_input_path, top_k=top_k, category=category)
            # Filter results with score > min_similarity
            filtered_hits = [r for r in hits if r["score"] > min_similarity]
            results[category] = filtered_hits
        except ValueError:
            # Category not found in index, skip it
            results[category] = []

    return results


def search_with_boosting(
    query: str,
    embedding_input_path: str,
    top_k: int = 5,
    category: str = None,
    boost_identifiers: bool = True,
    boost_comments: bool = True,
):
    """
    Enhanced search with field boosting for better relevance.

    Args:
        query: The search query string
        embedding_input_path: Path to the embedding input file
        top_k: Number of top results to return
        category: The category to search in
        boost_identifiers: Whether to boost matches in function/variable names
        boost_comments: Whether to boost matches in comments

    Returns:
        List of search results with boosted scores
    """
    base_results = search(
        query, embedding_input_path, top_k=top_k * 2, category=category
    )  # Get more results for boosting

    query_lower = query.lower()

    for result in base_results:
        original_score = result["score"]
        boost_factor = 1.0

        # Boost if query matches identifier
        if boost_identifiers and "identifier" in result["metadata"]:
            identifier = result["metadata"]["identifier"].lower()
            if query_lower in identifier or identifier in query_lower:
                boost_factor *= 1.5

        # Boost if query appears in comments
        if boost_comments:
            text = result["text"].lower()
            if "///" in result["text"] and any(
                word in text for word in query_lower.split()
            ):
                boost_factor *= 1.3

        result["score"] = original_score * boost_factor

    # Re-sort and return top_k
    base_results.sort(key=lambda x: x["score"], reverse=True)
    return base_results[:top_k]


if __name__ == "__main__":
    # Test query
    q = r"/// @inheritdoc IAccessControlDefaultAdminRules\n    function defaultAdminDelayIncreaseWait() public view virtual returns (uint48)"
    embedding_input_path = "out/solmate/embedding_input.json"  # Example path

    print("=== STANDARD BM25 SEARCH ===")
    # Use the standard search_all_categories function
    results = search_all_categories(
        q, embedding_input_path, top_k=3, min_similarity=10.0
    )

    # Display results for each category
    category_names = {
        "stateVariable": "STATE VARIABLES",
        "function": "FUNCTIONS",
        "modifier": "MODIFIERS",
        "event": "EVENTS",
        "struct": "STRUCTS",
        "enum": "ENUMS",
        "error": "ERRORS",
    }

    for category, hits in results.items():
        if hits:  # Only show categories that have results
            print(f"\n=== {category_names[category]} ===")
            for r in hits:
                print(
                    f"[{r['score']:.4f}] {r['metadata']['identifier']} ({
                      r['metadata']['category']}) in {r['metadata']['contract']}"
                )
                print(r["text"])
                print("-" * 80)

    # print("\n\n=== ENHANCED SEARCH WITH BOOSTING ===")
    # # Test enhanced search with boosting
    # for category in ["function", "stateVariable"]:
    #     try:
    #         enhanced_results = search_with_boosting(q, top_k=3, category=category)
    #         if enhanced_results:
    #             print(f"\n=== ENHANCED {category_names[category]} ===")
    #             for r in enhanced_results:
    #                 print(f"[{r['score']:.4f}] {r['metadata']['identifier']} ({r['metadata']['category']}) in {r['metadata']['contract']}")
    #                 print(r["text"])
    #                 print("-" * 80)
    #     except ValueError:
    #         continue
