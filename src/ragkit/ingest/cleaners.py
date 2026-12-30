"""Deletion-only cleaners preserve the original offset of every retained character."""

import re
from dataclasses import replace

from ragkit.core.registry import Registry, Variant
from ragkit.core.types import Document


def _retain(document, indices):
    return replace(
        document,
        text="".join(document.text[i] for i in indices),
        offsets=tuple(document.offsets[i] for i in indices),
    )


class Whitespace:
    """Collapse horizontal runs and trim lines without losing paragraph breaks."""

    def clean(self, document: Document) -> Document:
        keep = []
        for match in re.finditer(r"\S+|\n|(?<=\S)[^\S\n]+(?=\S)", document.text):
            start, end = match.span()
            keep.extend(range(start, start + 1 if match[0].isspace() else end))
        return _retain(document, keep)


class Boilerplate:
    def __init__(self, lines: list[str]):
        self.lines = set(lines)

    def clean(self, document: Document) -> Document:
        keep = []
        start = 0
        for line in document.text.splitlines(keepends=True):
            end = start + len(line)
            if line.rstrip("\r\n") not in self.lines:
                keep.extend(range(start, end))
            start = end
        return _retain(document, keep)


class Tagging:
    """Add configured tags and labels, preserving unrelated metadata."""

    def __init__(self, tags: list[str], labels: dict[str, str]):
        self.tags = tags
        self.labels = labels

    def clean(self, document: Document) -> Document:
        metadata = dict(document.metadata)
        metadata["tags"] = tuple(dict.fromkeys([*metadata.get("tags", ()), *self.tags]))
        metadata["labels"] = {**metadata.get("labels", {}), **self.labels}
        return replace(document, metadata=metadata)


def register_cleaners(registry: Registry):
    registry.register("ingest.cleaners", "whitespace", Variant(Whitespace))
    registry.register(
        "ingest.cleaners",
        "boilerplate",
        Variant(Boilerplate, {"lines": list}, frozenset({"lines"})),
    )
    registry.register(
        "ingest.cleaners",
        "tagging",
        Variant(Tagging, {"tags": list, "labels": dict}, frozenset({"tags", "labels"})),
    )
