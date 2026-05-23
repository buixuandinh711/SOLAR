import json
import os
import torch
from sentence_transformers import SentenceTransformer, util
from collections import defaultdict

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

global_index_cache = {}


def load_or_create_index(embedding_input_path: str):
    global global_index_cache

    if embedding_input_path in global_index_cache:
        return global_index_cache[embedding_input_path]

    model = SentenceTransformer("all-MiniLM-L12-v2", device=device)
    embedding_dir = os.path.basename(os.path.dirname(embedding_input_path))
    output_dir = os.path.join("out", embedding_dir)
    os.makedirs(output_dir, exist_ok=True)
    index_path = os.path.join(output_dir, "dense_index.pt")

    if not os.path.exists(index_path):
        print("Creating retrieval index...")

        with open(embedding_input_path, "r", encoding="utf-8") as f:
            entries = json.load(f)

        by_category = defaultdict(list)
        for entry in entries:
            category = entry["metadata"]["category"]
            by_category[category].append(entry)

        index = {}
        for category, items in by_category.items():
            texts = [e["text"] for e in items]
            metadatas = [e["metadata"] for e in items]
            embeddings = model.encode(
                texts,
                convert_to_tensor=True,
                show_progress_bar=True,
                device=device,
                normalize_embeddings=True,
            )

            index[category] = {
                "embeddings": embeddings,
                "texts": texts,
                "metadatas": metadatas,
            }

        torch.save(index, index_path)
        print(f"Retrieval index created and saved to {index_path}!")
    else:
        index = torch.load(index_path)

    global_index_cache[embedding_input_path] = (model, index)
    return model, index


def search(
    query: str,
    embedding_input_path: str,
    top_k: int,
    category: str,
    min_similarity: float = 0.0,
):
    model, index = load_or_create_index(embedding_input_path)

    query_embedding = model.encode(
        query,
        convert_to_tensor=True,
        device=device,
        normalize_embeddings=True,
    )

    if category not in list(index.keys()):
        raise ValueError(f"Category '{category}' not found in retrieval index.")
    data = index[category]

    results = []

    scores = util.cos_sim(query_embedding, data["embeddings"])[0]
    filtered_indices = (scores > min_similarity).nonzero(as_tuple=True)[0]
    filtered_scores = scores[filtered_indices]

    top_k_scores = torch.topk(filtered_scores, k=min(top_k, len(filtered_scores)))

    for score, idx in zip(top_k_scores.values, filtered_indices[top_k_scores.indices]):
        results.append(
            {
                "score": score.item(),
                "text": data["texts"][idx],
                "metadata": data["metadatas"][idx],
            }
        )

    results = sorted(results, key=lambda r: r["score"], reverse=True)[:top_k]
    return results


def search_all_categories(
    query: str, embedding_input_path: str, top_k: int = 3, min_similarity: float = 0.4
):
    """
    Search across all categories (function, modifier, stateVariable, struct, event, enum, error) and return results.

    Args:
        query: The search query string
        embedding_input_path: Path to the embedding input file
        top_k: Number of top results to return per category
        min_similarity: Minimum similarity score threshold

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
            # Filter results with similarity > min_similarity
            filtered_hits = [r for r in hits if r["score"] > min_similarity]
            results[category] = filtered_hits
        except ValueError:
            # Category not found in index, skip it
            results[category] = []

    return results
