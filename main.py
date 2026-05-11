

from data.dataset import RESUMES, JOB_DESCRIPTIONS
from engine.normalizer import normalize
from engine.vectorizer import build_vocabulary, compute_idf, build_tfidf_vector, build_jd_binary_vector
from engine.similarity import rank_candidates



print("=" * 60)
print("STEP 1 & 2 — Skill Normalization & Deduplication")
print("=" * 60)

normalized_resumes: list[tuple[str, list[str]]] = []

for resume in RESUMES:
    skills = normalize(resume["raw_skills"])
    normalized_resumes.append((resume["name"], skills))
    print(f"\n  [{resume['id']}] {resume['name']}")
    print(f"       Raw   : {resume['raw_skills']}")
    print(f"       Clean : {skills}")

skill_lists = [skills for _, skills in normalized_resumes]



print("\n" + "=" * 60)
print("STEP 3 — Vocabulary Construction")
print("=" * 60)

vocabulary = build_vocabulary(skill_lists)
print(f"\n  Total unique skills : {len(vocabulary)}")
print(f"  Vocabulary          : {vocabulary}")




print("\n" + "=" * 60)
print("STEP 4 — TF-IDF Computation")
print("=" * 60)

idf = compute_idf(vocabulary, skill_lists)

print("\n  IDF values (ln(10 / df)):")
for skill in vocabulary:
   
    df_val = sum(1 for s in skill_lists if skill in s)
    print(f"    {skill:<25} df={df_val}  IDF={idf[skill]:.6f}")

tfidf_vectors: list[tuple[str, list[float]]] = []

print("\n  TF-IDF vectors (non-zero entries only):")
for name, skills in normalized_resumes:
    vec = build_tfidf_vector(skills, vocabulary, idf)
    tfidf_vectors.append((name, vec))
    non_zero = {vocabulary[i]: round(v, 6) for i, v in enumerate(vec) if v > 0}
    print(f"\n    {name} (N={len(skills)})")
    for skill, val in non_zero.items():
        print(f"      {skill:<25} = {val:.6f}")




print("\n" + "=" * 60)
print("STEP 5 — JD Binary Vectors")
print("=" * 60)

jd_vectors: list[tuple[str, list[int]]] = []

for jd in JOB_DESCRIPTIONS:
    combined_skills = jd["required_skills"] + ", " + jd["preferred_skills"]
    vec = build_jd_binary_vector(combined_skills, vocabulary, normalize)
    jd_vectors.append((jd["id"], vec))
    active = [vocabulary[i] for i, v in enumerate(vec) if v == 1]
    print(f"\n  {jd['id']} — {jd['company']} ({jd['role']})")
    print(f"    Mapped skills : {active}")




print("\n" + "=" * 60)
print("STEP 6 — Cosine Similarity & Top-3 Rankings")
print("=" * 60)

jd_meta = {jd["id"]: jd for jd in JOB_DESCRIPTIONS}

for jd_id, jd_vec in jd_vectors:
    jd = jd_meta[jd_id]
    top3 = rank_candidates(tfidf_vectors, jd_vec, top_n=3)

    print(f"\n  {jd_id} — {jd['company']} ({jd['role']})")
    for rank, (name, score) in enumerate(top3, start=1):
        print(f"    #{rank}  {name:<20}  score = {score:.4f}")



print("\n" + "=" * 60)
print("FINAL OUTPUT — Submission Format")
print("=" * 60)

for jd_id, jd_vec in jd_vectors:
    jd = jd_meta[jd_id]
    top3 = rank_candidates(tfidf_vectors, jd_vec, top_n=3)
    result_str = ", ".join(f"{name}({score:.2f})" for name, score in top3)
    print(f"\n{jd_id} — {jd['company']} ({jd['role']})")
    print(result_str)

print("\n" + "=" * 60)
