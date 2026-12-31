from unittest.mock import Mock

from ragkit.core.types import Chunk, Query, Span
from ragkit.index.chroma import ChromaIndex


def test_distinct_chunks_and_cache(tmp_path):
    client = Mock()
    embedder = Mock()
    embedder.embed.side_effect = lambda texts, kind: [[1, 0] for _ in texts]
    store = ChromaIndex(embedder, client=client)
    store.build(
        [
            Chunk("a", Span("a", 0, 1), "a", ("a", "b")),
            Chunk("c", Span("c", 0, 1), "c", ("c",)),
        ]
    )
    path = tmp_path / "rows"
    store.save(path)
    store.remove({"a"})
    assert len(store.collection.add.call_args.kwargs["ids"]) == 1
    store.load(path)
    store.collection.query.side_effect = [
        {"ids": [["0", "1"]], "distances": [[0, 0.2]]},
        {"ids": [["0", "1", "2"]], "distances": [[0, 0.2, 0.5]]},
    ]
    assert [(h.chunk.id, h.score) for h in store.search(Query("q"), 2)] == [
        ("a", 1),
        ("c", 0.5),
    ]
