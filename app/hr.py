import re
from .guardrails import folded
from .retrieval import Hit


def clauses(chosen: dict[str, Hit], pattern: str) -> list[str]:
    results = []
    for label, hit in chosen.items():
        for clause in re.split(r"(?<=[.!?])\s+|\n+", hit.chunk.text):
            if re.search(pattern, folded(clause)):
                results.append(f"{clause.strip()} [{label}]")
    return results


CONDITION = (r"\b(if|only|eligible|eligibility|approv\w*|approval|after|at least|"
             r"si|sous reserve|autorisation|accord|anciennete|minimum|au moins|plafond)\b")
EXCEPTION = r"\b(except\w*|unless|excluded?|ineligible|sauf|hors|exclu\w*|ne sont pas)\b"
FINE_PRINT = r"\b(must|within|only|maximum|up to|requires?|before|doit|doivent|avant|plafond|delai)\b"
