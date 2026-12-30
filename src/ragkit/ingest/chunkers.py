"""Chunk cleaned text in characters and report original document coordinates."""

import re

from ragkit.core.registry import Registry, Variant
from ragkit.core.types import Chunk, Document

from .fixed import Fixed, validate_window
from .spans import make_chunks


class Recursive(Fixed):
    """Prefer paragraph, line and word boundaries before splitting a word."""

    def _end(self, text, start):
        limit = super()._end(text, start)
        if limit == len(text):
            return limit
        for separator in ("\n\n", "\n", " "):
            index = text.rfind(separator, start + self.overlap, limit)
            if index != -1:
                return index + len(separator)
        return limit


class DocumentStructure:
    """Keep each Markdown heading with its section and retain any preamble."""

    def chunk(self, document: Document) -> list[Chunk]:
        starts = []
        fence = None
        offset = 0
        for line in document.text.splitlines(keepends=True):
            if fence:
                if fence.fullmatch(line.rstrip("\r\n")):
                    fence = None
            elif match := re.match(r" {0,3}(`{3,}|~{3,})(.*)", line):
                marker = match[1]
                # Backtick fence info strings cannot contain a backtick.
                if marker[0] == "~" or "`" not in match[2]:
                    fence = re.compile(r" {0,3}" + marker + marker[0] + r"*[ \t]*")
            elif re.match(r" {0,3}#{1,6}[ \t]+", line):
                starts.append(offset)
            offset += len(line)
        return make_chunks(
            document, zip([0, *starts], [*starts, len(document.text)], strict=True)
        )


def register_chunkers(registry: Registry):
    for name, cls in (("fixed", Fixed), ("recursive", Recursive)):
        registry.register(
            "ingest.chunker",
            name,
            Variant(cls, {"size": int, "overlap": int}, validate=validate_window),
        )
    registry.register("ingest.chunker", "document", Variant(DocumentStructure))
