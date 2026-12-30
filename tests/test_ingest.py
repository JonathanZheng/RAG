import pytest

from ragkit.core.registry import Registry
from ragkit.core.types import Document, Span
from ragkit.ingest.chunkers import (
    DocumentStructure,
    Recursive,
    register_chunkers,
)
from ragkit.ingest.cleaners import Boilerplate, Tagging, Whitespace, register_cleaners
from ragkit.ingest.fixed import Fixed
from ragkit.ingest.spans import original_span


@pytest.mark.parametrize("chunker", [Fixed(), Recursive(), DocumentStructure()])
def test_internal_deletion(chunker):
    original = Document(
        "d",
        "  a   b  \nfooter\nc ",
        "docs",
        {"tags": ["old"], "labels": {"lang": "en"}},
    )
    cleaned = Boilerplate(["footer"]).clean(Whitespace().clean(original))
    tagged = Tagging(["old", "new"], {"kind": "guide"}).clean(cleaned)
    assert tagged.text == "a b\nc"
    assert tagged.offsets == (2, 3, 6, 9, 17)
    assert original_span(tagged, 0, 5) == Span("d", 2, 18)
    (chunk,) = chunker.chunk(tagged)
    assert chunk.span == Span("d", 2, 18)
    assert chunk.search_texts == (chunk.text,) == (tagged.text,)
    assert chunk.metadata == {
        "tags": ("old", "new"),
        "labels": {"lang": "en", "kind": "guide"},
    }
    assert original.metadata["tags"] == ("old",)


def test_insertions_have_no_original_coordinates():
    doc = Document("d", "+x+", "docs", offsets=(None, 5, None))
    assert original_span(doc, 0, 3) == Span("d", 5, 6)
    assert original_span(doc, 0, 1) is None
    assert [c.text for c in Fixed(1).chunk(doc)] == ["x"]


@pytest.mark.parametrize(
    ("chunker", "text", "expected"),
    [
        (Fixed(4, 2), "abcdef", ["abcd", "cdef"]),
        (Recursive(6), "a\n\nb c defghij", ["a\n\n", "b c ", "defghi", "j"]),
        (Recursive(4, 1), "ab cdef", ["ab ", " cde", "ef"]),
        (
            DocumentStructure(),
            "intro\n# A\nx\n## B\ny",
            ["intro\n", "# A\nx\n", "## B\ny"],
        ),
        (Fixed(1), "  ", []),
        (DocumentStructure(), "", []),
    ],
)
def test_boundaries(chunker, text, expected):
    assert [c.text for c in chunker.chunk(Document("d", text, "docs"))] == expected


def test_registration():
    registry = Registry()
    register_cleaners(registry)
    register_chunkers(registry)
    for name, cls in (
        ("whitespace", Whitespace),
        ("boilerplate", Boilerplate),
        ("tagging", Tagging),
    ):
        assert registry.lookup("ingest.cleaners", name).implementation is cls
    assert (
        registry.lookup("ingest.chunker", "document").implementation
        is DocumentStructure
    )
    for name in ("fixed", "recursive"):
        variant = registry.lookup("ingest.chunker", name)
        for size, overlap in [(0, 0), (3, -1), (3, 3)]:
            with pytest.raises(ValueError):
                variant.validate({"size": size, "overlap": overlap})


@pytest.mark.parametrize("marker", ["```", "~~~", "````", "~~~~"])
def test_fenced_comments_are_not_headings(marker):
    intro = f"intro\n{marker}sh\n# comment\n{marker}\n"
    text = intro + "# Real"
    chunks = DocumentStructure().chunk(Document("d", text, "docs"))
    assert [c.text for c in chunks] == [intro, "# Real"]
    assert [c.span for c in chunks] == [
        Span("d", 0, len(intro)),
        Span("d", len(intro), len(text)),
    ]


def test_only_matching_fence_closes_example():
    text = "  ~~~~sh\n~~~\n```\n~~~~ trailing\n# comment\n  ~~~~~\n# Real"
    assert [c.text for c in DocumentStructure().chunk(Document("d", text, "docs"))] == [
        text[:-6],
        "# Real",
    ]


@pytest.mark.parametrize("name", ["fixed", "recursive"])
def test_window_defaults(name):
    registry = Registry()
    register_chunkers(registry)
    variant = registry.lookup("ingest.chunker", name)
    assert not variant.required_params
    variant.validate({})
    chunks = variant.implementation().chunk(Document("d", "a" * 401, "docs"))
    assert [c.span for c in chunks] == [Span("d", 0, 400), Span("d", 400, 401)]
