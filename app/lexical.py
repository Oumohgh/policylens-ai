import math
import re
from collections import Counter


class BM25:
    def __init__(self, texts: list[str]):
        self.rows = [Counter(self.tokens(t)) for t in texts]
        self.lengths = [sum(row.values()) for row in self.rows]
        self.average = sum(self.lengths) / len(texts) or 1
        self.df = Counter(term for row in self.rows for term in row)

    @staticmethod
    def tokens(text: str) -> list[str]:
        return re.findall(r"[^\W_]+", text.casefold())

    def rank(self, question: str) -> dict[int, int]:
        scores = Counter()
        for term in set(self.tokens(question)):
            frequency = self.df[term]
            if not frequency:
                continue
            idf = math.log1p((len(self.rows) - frequency + 0.5) / (frequency + 0.5))
            for i, row in enumerate(self.rows):
                count = row[term]
                if count:
                    norm = 1.2 * (0.25 + 0.75 * self.lengths[i] / self.average)
                    scores[i] += idf * count * 2.2 / (count + norm)
        return {i: rank for rank, (i, _) in enumerate(scores.most_common(), 1)}
