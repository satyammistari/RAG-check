import numpy as np
import pytest
from rag_check.ingester import Chunk
from rag_check.scorer import cosine_similarity, distance_to_score, score_chunks


def test_identical_vectors_return_one() -> None:
    vec = np.array([1.0, 0.0, 0.0])
    result = cosine_similarity(vec, vec)
    assert abs(result - 1.0) < 1e-6


def test_orthogonal_vectors_return_zero() -> None:
    vec_a = np.array([1.0, 0.0])
    vec_b = np.array([0.0, 1.0])
    result = cosine_similarity(vec_a, vec_b)
    assert abs(result) < 1e-6


def test_opposite_vectors_return_negative_one() -> None:
    vec_a = np.array([1.0, 0.0])
    vec_b = np.array([-1.0, 0.0])
    result = cosine_similarity(vec_a, vec_b)
    assert abs(result - (-1.0)) < 1e-6


def test_zero_vector_returns_zero() -> None:
    zero = np.array([0.0, 0.0])
    vec = np.array([1.0, 0.0])
    assert cosine_similarity(zero, vec) == 0.0


def test_distance_zero_returns_score_one() -> None:
    assert distance_to_score(0.0) == 1.0


def test_distance_one_returns_score_half() -> None:
    assert abs(distance_to_score(1.0) - 0.5) < 1e-6


def test_high_distance_returns_low_score() -> None:
    assert distance_to_score(100.0) < 0.02


def test_score_chunks_sorted_by_score() -> None:
    chunk1 = Chunk("a", "f1.txt", 0, 0, 1)
    chunk2 = Chunk("b", "f1.txt", 1, 1, 2)
    chunk3 = Chunk("c", "f1.txt", 2, 2, 3)
    chunks = [chunk1, chunk2, chunk3]
    # distances: 0.5 -> 0.67, 0.2 -> 0.83, 1.0 -> 0.5
    distances = [0.5, 0.2, 1.0]
    query_emb = np.array([1.0, 0.0])
    chunk_embs = [np.array([1.0, 0.0]), np.array([0.9, 0.1]), np.array([0.5, 0.5])]

    scored = score_chunks(query_emb, chunk_embs, chunks, distances)
    assert len(scored) == 3
    assert scored[0].relevance_score >= scored[1].relevance_score >= scored[2].relevance_score
    assert scored[0].rank == 1
    assert scored[1].rank == 2
    assert scored[2].rank == 3


def test_cosine_similarity_with_real_vectors() -> None:
    rng = np.random.default_rng(42)
    vec_a = rng.random(384)
    vec_b = rng.random(384)
    result = cosine_similarity(vec_a, vec_b)
    assert -1.0 <= result <= 1.0
