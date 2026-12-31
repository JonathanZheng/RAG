import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ragkit.core.types import Chunk, Scored, Span

# Bump on changes to the corresponding enrichment prompt or reply schema.
PROMPT_VERSIONS = {"contextual": 1, "hypothetical_questions": 1}


def document_version(document):
    return sha256(json.dumps(asdict(document), sort_keys=True).encode()).hexdigest()


def cached_build(index, chunks, documents, config, *, dense, chunk_revision=None):
    settings = config["index"]
    key = sha256()
    for item in [
        1,
        config["ingest"],
        settings["store"],
        (settings["embedder"], index.embedder.passage_revision) if dense else None,
    ]:
        key.update(json.dumps(item, sort_keys=True).encode())
    if chunk_revision is not None:
        key.update(json.dumps(chunk_revision, sort_keys=True).encode())
    if enrichers := config["ingest"].get("enrichers"):
        versions = [PROMPT_VERSIONS[b["name"]] for b in enrichers]
        key.update(json.dumps([config["model"], versions], sort_keys=True).encode())
    previous = Path(".cache/latest") / key.hexdigest()
    for document in documents:
        key.update(document_version(document).encode())
    for record in chunks:
        key.update(json.dumps(asdict(record), sort_keys=True).encode())
    path = Path(".cache/index") / key.hexdigest()
    if path.exists():
        index.load(path)
    else:
        if documents and previous.exists():
            index.load(previous)
            # Features depend on the search text and the settings above.
            known = {}
            rows = iter(index.rows)
            for chunk, feature in rows:
                first, *rest = chunk.search_texts
                known[first] = feature
                for text in rest:
                    known[text] = next(rows)[1]
            missing = {}
            for chunk in chunks:
                for text in chunk.search_texts:
                    if text not in known and text not in missing:
                        missing[text] = replace(chunk, search_texts=(text,))
            index.build(list(missing.values()))
            known.update(zip(missing, (v for _, v in index.rows), strict=True))
            index.rows = [
                (chunk, known[text]) for chunk in chunks for text in chunk.search_texts
            ]
        else:
            index.build(chunks)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            pending = Path(temp) / "rows"
            index.save(pending)
            pending.replace(path)
    if documents:
        previous.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=previous.parent) as temp:
            link = Path(temp) / "rows"
            link.hardlink_to(path)
            link.replace(previous)


class Rows:
    """One JSON row per search text. The configured adapter restores its features."""

    def __init__(self):
        self.rows = []

    def build(self, chunks):
        self.rows.clear()
        self.add(chunks)

    def remove(self, document_ids):
        self.rows = [
            row for row in self.rows if row[0].span.document_id not in document_ids
        ]

    def save(self, path):
        with path.open("w", encoding="utf8") as stream:
            for chunk, features in self.rows:
                stream.write(
                    json.dumps([asdict(chunk), self.serialize(features)]) + "\n"
                )

    def load(self, path):
        rows = []
        with path.open(encoding="utf8") as stream:
            for line in stream:
                chunk, features = json.loads(line)
                chunk["span"] = Span(**chunk["span"])
                rows.append((Chunk(**chunk), self.restore(features)))
        self.rows = rows

    def rank(self, scores, k):
        best = {}
        for (chunk, _), score in zip(self.rows, scores, strict=True):
            if chunk.id not in best or score > best[chunk.id].score:
                best[chunk.id] = Scored(chunk, float(score), self.name)
        return sorted(best.values(), key=lambda hit: hit.score, reverse=True)[:k]
