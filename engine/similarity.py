

import math


def cosine_similarity(vec_a: list, vec_b: list) -> float:
 
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def rank_candidates(
    tfidf_vectors: list[tuple[str, list[float]]],
    jd_vector: list[int],
    top_n: int = 3,
) -> list[tuple[str, float]]:
    
    scores = [
        (name, cosine_similarity(vec, jd_vector))
        for name, vec in tfidf_vectors
    ]

    
    scores.sort(key=lambda x: (-x[1], x[0]))

    return scores[:top_n]
