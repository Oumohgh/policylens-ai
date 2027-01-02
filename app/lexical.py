import math
import re
import unicodedata
from collections import Counter, defaultdict


class BM25:
    def __init__(self, texts: list[str]):
        self.rows = [Counter(self.tokens(t)) for t in texts]
        self.lengths = [sum(row.values()) for row in self.rows]
        self.average = (sum(self.lengths) / len(texts) if texts else 0) or 1
        self.postings = defaultdict(list)
        for i, row in enumerate(self.rows):
            for term, count in row.items():
                self.postings[term].append((i, count))

    @staticmethod
    def tokens(text: str) -> list[str]:
        canonical = unicodedata.normalize("NFKC", text).casefold()
        return re.findall(r"[^\W_]+", canonical)

    def rank(self, question: str) -> dict[int, int]:
        scores = Counter()
        # Stable term order and row-based tie break keep RRF rankings reproducible.
        for term in sorted(set(self.tokens(question))):
            matches = self.postings.get(term, ())
            frequency = len(matches)
            if not frequency:
                continue
            idf = math.log1p((len(self.rows) - frequency + 0.5) / (frequency + 0.5))
            for i, count in matches:
                norm = 1.2 * (0.25 + 0.75 * self.lengths[i] / self.average)
                scores[i] += idf * count * 2.2 / (count + norm)
        ranked = sorted(scores, key=lambda row: (-scores[row], row))
        return {row: rank for rank, row in enumerate(ranked, 1)}
