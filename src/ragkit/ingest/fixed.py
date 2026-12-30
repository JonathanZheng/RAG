from ragkit.core.types import Chunk, Document

from .spans import make_chunks


def validate_window(params):
    if not 0 <= params.get("overlap", 0) < params.get("size", 400):
        raise ValueError("Expected 0 <= overlap < size")


class Fixed:
    def __init__(self, size: int = 400, overlap: int = 0):
        validate_window({"size": size, "overlap": overlap})
        self.size = size
        self.overlap = overlap

    def _end(self, text, start):
        return min(start + self.size, len(text))

    def _ranges(self, text):
        start = 0
        while start < len(text):
            end = self._end(text, start)
            yield start, end
            if end == len(text):
                break
            start = end - self.overlap

    def chunk(self, document: Document) -> list[Chunk]:
        return make_chunks(document, self._ranges(document.text))
