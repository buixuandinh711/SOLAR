import torch
from sentence_transformers import SentenceTransformer, util

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = SentenceTransformer("all-MiniLM-L12-v2", device=device)


def compare_cosine_similarity(str1, str2):
    """
    Compare cosine similarity between two strings using sentence embeddings.
    Returns a similarity score between 0 and 1 (1 = identical, 0 = completely different).
    """
    embedding1 = model.encode(str1, convert_to_tensor=True, normalize_embeddings=True)
    embedding2 = model.encode(str2, convert_to_tensor=True, normalize_embeddings=True)

    similarity = util.cos_sim(embedding1, embedding2)[0][0].item()
    return similarity


if __name__ == "__main__":
    # Example usage
    string1 = r"""/// @inheritdoc IAllocationManagerActions
    function modifyAllocations(
        address operator,
        AllocateParams[] memory params
    ) external onlyWhenNotPaused(PAUSED_MODIFY_ALLOCATIONS)"""
    
    string2 = r"""/// @notice Modifies the proportions of slashable stake allocated to an operator set from a list of strategies
    /// Note that deallocations remain slashable for DEALLOCATION_DELAY blocks therefore when they are cleared they may
    /// free up less allocatable magnitude than initially deallocated.
    /// @param operator the operator to modify allocations for
    /// @param params array of magnitude adjustments for one or more operator sets
    /// @dev Updates encumberedMagnitude for the updated strategies
    function modifyAllocations(
        address operator,
        AllocateParams[] calldata params
    ) external;"""

    score = compare_cosine_similarity(string1, string2)
    print(f"Cosine similarity between '{string1}' and '{string2}': {score:.4f}")
