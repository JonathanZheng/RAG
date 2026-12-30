from ragkit.core.types import Chunk, Document, Span


def original_span(document: Document, start: int, end: int) -> Span | None:
    offsets = [i for i in document.offsets[start:end] if i is not None]
    if not offsets:
        return None
    return Span(document.id, offsets[0], offsets[-1] + 1)


def make_chunks(document, ranges):
    chunks = []
    for start, end in ranges:
        text = document.text[start:end]
        span = original_span(document, start, end)
        if span and text.strip():
            chunks.append(
                Chunk(
                    f"{document.id}:{start}",
                    span,
                    text,
                    (text,),
                    document.metadata,
                )
            )
    return chunks
