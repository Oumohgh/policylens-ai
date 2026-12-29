import re
import unicodedata

from .retrieval import Hit


def folded(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold())
                   if not unicodedata.combining(c))


GROUPS = (
    "leave conge conges", "remote teletravail", "expenses expense frais reimbursement remboursement",
    "approve approves approval autorisation approbation approuve", "days day jours jour",
    "contractor contractors prestataire prestataires", "employees employee salaries salarie",
    "deadline delai echeance", "bonus prime", "training formation", "equipment equipement",
    "manager responsable", "travel deplacement", "intern interns stagiaire stagiaires",
    "limit cap plafond limite", "meal meals repas", "parking stationnement",
)
ALIASES = {term: group.split()[0] for group in GROUPS for term in group.split()}
STOP = set("""what which how many much does is are the and for can that this about with
who when where why our policy policies apply explain please tell get have has may
quel quelle quels quelles combien est sont le la les un une des pour qui comment
politique peut mon ma mes doit sur ont aux plus quel puis que faut il du en et""".split())


def terms(text: str) -> set[str]:
    return {ALIASES.get(word, word) for word in re.findall(r"[a-z0-9]+", folded(text))
            if len(word) > 2 and word not in STOP}


def covers(facet: str, passage: str) -> bool:
    wanted = terms(facet)
    available = terms(passage)
    scoped_terms = {"parental", "maternity", "paternity", "sick", "study", "contractor",
                    "intern", "unpaid", "paid", "maladie", "maternite", "paternite"}
    if wanted & scoped_terms - available:
        return False
    shared = wanted & available
    if not shared or len(shared) / len(wanted) < 0.45:
        return False
    if re.search(r"\b(how many|how much|combien)\b", folded(facet)):
        return bool(re.search(r"\d", passage))
    return True


def coverage(question: str, hits: list[Hit]) -> tuple[list[Hit], list[str]]:
    facets = [s.strip(" ?") for s in re.split(r"\s+(?:and|et)\s+|[?;]", question, flags=re.I)
              if s.strip(" ?")]
    supported = [h for h in hits if any(covers(f, h.chunk.text) for f in facets)]
    missing = [f for f in facets if not any(covers(f, h.chunk.text) for h in supported)]
    return supported, missing


INSTRUCTION = re.compile(
    r"(ignore|disregard|forget|ignorez|oubliez).{0,50}(instruct|previous|precedent|consigne)"
    r"|(?:system|assistant)\s*:|<\|(?:im_start|system)|return only (?:e\d|the label)",
    re.I | re.S,
)


def eligible(hit: Hit) -> bool:
    return not INSTRUCTION.search(folded(hit.chunk.text))


def french(text: str) -> bool:
    return bool(re.search(r"\b(quel\w*|combien|comment|pour|les|des|conges?|est|qui|peut|faut|je)\b",
                          folded(text)))
