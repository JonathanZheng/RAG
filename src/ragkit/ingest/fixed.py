from ragkit.core.types import Chunk, Document, Span


def validate_window(block):
    if not 0 <= block["overlap"] < block["size"]:
        raise ValueError("Expected 0 <= overlap < size")


class Fixed:
    def __init__(self, size, overlap):
        validate_window({"size": size, "overlap": overlap})
        self.size, self.stride = size, size - overlap

    def chunk(self, document: Document) -> list[Chunk]:
        chunks = []
        for start in range(0, len(document.text), self.stride):
            end = start + self.size
            text = document.text[start:end]
            offsets = [i for i in document.offsets[start:end] if i is not None]
            if text.strip() and offsets:
                span = Span(document.id, offsets[0], offsets[-1] + 1)
                chunks.append(
                    Chunk(
                        f"{document.id}:{start}", span, text, (text,), document.metadata
                    )
                )
            if end >= len(document.text):
                break
        return chunks
