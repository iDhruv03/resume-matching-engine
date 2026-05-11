

import math


def build_vocabulary(normalized_resumes: list[list[str]]) -> list[str]:
   
    all_skills: set[str] = set()
    for skills in normalized_resumes:
        all_skills.update(skills)
    return sorted(all_skills)


def compute_idf(vocabulary: list[str], normalized_resumes: list[list[str]]) -> dict[str, float]:
    
    total_docs = len(normalized_resumes)

    df: dict[str, int] = {skill: 0 for skill in vocabulary}
    for skills in normalized_resumes:
        for skill in skills:
            df[skill] += 1

    idf: dict[str, float] = {
        skill: math.log(total_docs / df[skill])
        for skill in vocabulary
    }
    return idf


def build_tfidf_vector(
    skills: list[str],
    vocabulary: list[str],
    idf: dict[str, float],
) -> list[float]:
    
    N = len(skills)
    skill_set = set(skills)
    vector = []
    for skill in vocabulary:
        if skill in skill_set:
            tf = 1.0 / N
            vector.append(tf * idf[skill])
        else:
            vector.append(0.0)
    return vector


def build_jd_binary_vector(
    jd_skills_raw: str,
    vocabulary: list[str],
    normalizer_fn,
) -> list[int]:
    
    jd_skills = set(normalizer_fn(jd_skills_raw))
    return [1 if skill in jd_skills else 0 for skill in vocabulary]
