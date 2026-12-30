import re
from collections import Counter
from math import log1p

from .rows import Rows


def tokens(text):
    return Counter(re.findall(r"\w+", text.casefold()))


def jaccard(rows, terms):
    for _, counts in rows:
        union = terms | counts.keys()
        yield len(terms & counts.keys()) / len(union) if union else 0


def bm25(rows, terms):
    n = len(rows)
    average = sum(counts.total() for _, counts in rows) / n or 1
    frequency = Counter(term for _, counts in rows for term in terms & counts.keys())
    weights = {t: log1p((n - df + 0.5) / (df + 0.5)) for t, df in frequency.items()}
    for _, counts in rows:
        penalty = 1.2 * (0.25 + 0.75 * counts.total() / average)
        yield sum(
            weights[t] * counts[t] * 2.2 / (counts[t] + penalty)
            for t in terms
            if t in counts
        )


class KeywordIndex(Rows):
    serialize = dict
    restore = Counter

    def __init__(self, similarity=bm25):
        super().__init__()
        self.similarity = similarity
        self.name = similarity.__name__

    def add(self, chunks):
        self.rows.extend(
            (chunk, tokens(text)) for chunk in chunks for text in chunk.search_texts
        )

    def search(self, query, k):
        if not self.rows:
            return []
        ranked = self.rank(self.similarity(self.rows, tokens(query.text).keys()), k)
        return [hit for hit in ranked if hit.score > 0]
