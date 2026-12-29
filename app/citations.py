import re
from .retrieval import Hit


def selected_evidence(completion: str, included: dict[str, Hit]) -> dict[str, Hit]:
    """Require a complete label list. Bibliographic metadata always comes from stored rows."""
    value = completion.strip()
    if not re.fullmatch(r"E[1-9]\d*(?:(?:\s*,\s*|\s+)E[1-9]\d*)*", value):
        return {}
    labels = re.findall(r"E\d+", value)
    if any(label not in included for label in labels):
        return {}
    return {label: included[label] for label in labels}
