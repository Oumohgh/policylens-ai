from app.schemas import Response


def answer_metrics(response: Response, case: dict, chunks: dict) -> dict:
    refused = response.status == "insufficient_evidence"
    expected = case.get("status")
    result = {}
    if expected:
        result["status_accuracy"] = int(response.status == expected)
        if expected == "insufficient_evidence":
            result["correct_refusal"] = int(refused)
            result["unsupported_answer"] = int(not refused)
        else:
            result["false_refusal"] = int(refused)
    included = {row.chunk_id for row in response.retrieval if row.included}
    if response.sources:
        valid, supported = [], []
        for src in response.sources:
            chunk = chunks.get(src.chunk_id)
            exists = bool(chunk and chunk.chunk_id in included and chunk.source == src.source
                          and chunk.page_number == src.page)
            valid.append(exists)
            supported.append(exists and f"{chunk.text} [{src.label}]" in response.answer)
        result["citation_validity"] = sum(valid) / len(valid)
        result["verbatim_citation_support"] = sum(supported) / len(supported)
        if case.get("relevant") is not None:
            result["cited_source_relevance"] = sum(s.source in case["relevant"] for s in response.sources) / len(valid)
    if case.get("required"):
        result["reference_coverage"] = sum(s in response.answer for s in case["required"]) / len(case["required"])
        result["reference_correctness"] = int(result["reference_coverage"] == 1 and response.status == expected)
    if case.get("exceptions"):
        result["exception_recall"] = sum(any(s in e for e in response.exceptions) for s in case["exceptions"]) / len(case["exceptions"])
    return result
