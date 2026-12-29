from statistics import mean


def retrieval_metrics(ranked: list[str], relevant: list[str] | None, k: int) -> dict:
    if not relevant:
        return {}
    found = list(dict.fromkeys(ranked))[:k]
    gold = set(relevant)
    matches = [rank for rank, item in enumerate(found, 1) if item in gold]
    return {"recall_at_k": len(matches) / len(gold), "precision_at_k": len(matches) / k,
            "mrr_at_k": 1 / matches[0] if matches else 0, "hit_at_k": int(bool(matches))}


def macro(rows: list[dict]) -> dict:
    keys = sorted({key for row in rows for key in row})
    return {key: {"mean": mean(row[key] for row in rows if key in row),
                  "n": sum(key in row for row in rows)} for key in keys}
