

from data.skill_aliases import SKILL_ALIASES


_MULTI_WORD_KEYS = sorted(
    [k for k in SKILL_ALIASES if " " in k],
    key=lambda x: -len(x),
)


def normalize(raw_skills: str) -> list[str]:
  
    tokens = [t.strip() for t in raw_skills.lower().split(",")]

    canonical = []
    for token in tokens:
        matched = False

       
        for phrase in _MULTI_WORD_KEYS:
            if phrase in token:
                canonical.append(SKILL_ALIASES[phrase])
                matched = True
                break

        if not matched:
            if token in SKILL_ALIASES:
                canonical.append(SKILL_ALIASES[token])
           
    seen: set[str] = set()
    deduped: list[str] = []
    for skill in canonical:
        if skill not in seen:
            seen.add(skill)
            deduped.append(skill)

    return deduped
