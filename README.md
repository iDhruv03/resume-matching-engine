# Resume Matching Engine
**Redrob AI Campus Hackathon — Individual Competition**

Matches 10 student resumes against 3 Korean tech company job descriptions using TF-IDF vectors and cosine similarity. Built with pure Python (no external libraries).

---

## Project Structure

```
resume-matching-engine/
├── main.py                   # Entry point — runs the full pipeline
├── data/
│   ├── __init__.py
│   ├── dataset.py            # Raw resume + JD data
│   └── skill_aliases.py      # SKILL_ALIASES mapping (exact, as provided)
├── engine/
│   ├── __init__.py
│   ├── normalizer.py         # Step 1 & 2: normalize + deduplicate skills
│   ├── vectorizer.py         # Step 3 & 4: vocabulary, TF-IDF, JD binary vectors
│   └── similarity.py         # Step 5: cosine similarity + top-3 ranking
└── README.md
```

---

## How to Run

```bash
python main.py
```

Requires Python 3.10+ (uses `list[str]` type hints). No external libraries needed.

---

## Pipeline

| Step | Module | What it does |
|------|--------|--------------|
| 1 | `normalizer.py` | Split on commas, lowercase, match multi-word phrases first, apply alias map, discard unknowns |
| 2 | `normalizer.py` | Deduplicate canonical skills per resume |
| 3 | `vectorizer.py` | Build shared vocabulary (alphabetically sorted) from all resume skills |
| 4 | `vectorizer.py` | Compute TF-IDF vectors for resumes; binary vectors for JDs |
| 5 | `similarity.py` | Cosine similarity → rank top-3 candidates per JD |

---

## Formulas Used

```
TF(skill, resume)  = 1 / N                  # N = unique skills after dedup
IDF(skill)         = ln( 10 / df(skill) )   # natural log, no smoothing
TF-IDF             = TF × IDF

Cosine(A, B)       = (A · B) / (|A| × |B|) # A = TF-IDF vector, B = JD binary vector
```

---

## Results

```
JD-1 — Kakao (ML Engineer)
Sneha Patel(0.57), Karan Mehta(0.53), Arjun Sharma(0.40)

JD-2 — Naver (Backend Engineer)
Rahul Gupta(0.81), Ananya Krishnan(0.28), Deepika Rao(0.19)

JD-3 — Line (Frontend Engineer)
Aditya Kumar(0.67), Priya Nair(0.58), Ananya Krishnan(0.35)
```

---

## Rules Followed
- No external libraries (no numpy, pandas, sklearn)
- Only standard library modules used: `math`
- SKILL_ALIASES not modified
- Scores rounded to 2 decimal places
- Ties broken alphabetically by candidate name
