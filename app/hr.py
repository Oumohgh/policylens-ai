import re
from .guardrails import folded
from .retrieval import Hit


def conflicting(included: dict[str, Hit]) -> dict[str, Hit]:
    """Conservative candidate pairs. Keep dates, employee scope and exceptions in the key."""
    seen = {}
    conflicts = {}
    for label, hit in included.items():
        text = folded(hit.chunk.text)
        # Ignore Markdown titles when matching the body, compare explicit headings separately.
        body = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
        amounts = list(re.finditer(r"\b\d+(?:[.,]\d+)?(?=\s*(?:days?|jours?|euros?|usd|hours?|heures?)\b)", body))
        if len(amounts) != 1:
            continue
        amount = amounts[0]
        frame = body[:amount.start()] + "<value>" + body[amount.end():]
        key = (hit.chunk.section_title, hit.chunk.policy_category, frame.strip())
        for previous, value, doc in seen.get(key, []):
            if value != amount.group() and doc != hit.chunk.document_id:
                conflicts[previous] = included[previous]
                conflicts[label] = hit
        seen.setdefault(key, []).append((label, amount.group(), hit.chunk.document_id))
    return conflicts


def simplify(clause: str) -> str:
    replacements = {"prior to": "before", "in the event that": "if",
                    "subsequent to": "after", "in order to": "to",
                    "préalablement à": "avant", "dans le cas où": "si",
                    "afin de": "pour"}
    for term, replacement in replacements.items():
        clause = re.sub(r"\b" + term + r"\b", replacement, clause, flags=re.I)
    return clause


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
