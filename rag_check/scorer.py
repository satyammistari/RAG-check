import numpy as np
from dataclasses import dataclass

from rag_check.ingester import Chunk


@dataclass
class ScoredChunk:
    chunk: Chunk
    relevance_score: float
    rank: int
    raw_distance: float


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.
    Formula: dot(A,B) / (norm(A) * norm(B))
    Returns float between -1.0 and 1.0.
    Returns 0.0 if either vector is zero.
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def distance_to_score(distance: float) -> float:
    """
    Convert ChromaDB L2 distance to a 0.0-1.0 relevance score.
    Formula: 1 / (1 + distance)
    Lower distance = higher score.
    """
    return 1.0 / (1.0 + distance)


def score_chunks(
    query_embedding: np.ndarray,
    chunk_embeddings: list[np.ndarray],
    chunks: list[Chunk],
    distances: list[float],
) -> list[ScoredChunk]:
    """
    Take raw ChromaDB results and return ranked ScoredChunk list.
    Sort by relevance_score descending (rank 1 = most relevant).
    Convert distances to scores using distance_to_score().
    """
    scored = []
    for i, (chunk, dist) in enumerate(zip(chunks, distances)):
        score = distance_to_score(float(dist))
        scored.append(
            ScoredChunk(
                chunk=chunk,
                relevance_score=score,
                rank=0,
                raw_distance=float(dist),
            )
        )
    scored.sort(key=lambda x: x.relevance_score, reverse=True)
    for i, sc in enumerate(scored):
        sc.rank = i + 1
    return scored
