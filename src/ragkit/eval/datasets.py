"""Fixed evaluation corpora with separately selected question sets."""

import csv
import json
from hashlib import sha256
from pathlib import Path

from ragkit.core.registry import Registry, Variant
from ragkit.core.types import Document, Question, Span


def _rows(name):
    with Path(__file__).with_name(name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


SOURCES = {row["file"]: row for row in _rows("sources.csv")}


def verify(data, expected, name):
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {name}")


SAMPLE_HASH = "fcded536a2ef38ba817450416ef40157e7bd01689c5bafb8dc1095c9dc46984a"


def _validate(block):
    if block["split"] not in ("dev", "test"):
        raise ValueError("dataset.split must be dev or test")
    if block.get("small") and block["split"] != "dev":
        raise ValueError("dataset.small requires dev")


class _Dataset:
    def __init__(self, split: str, small: bool = False, root: Path = Path("downloads")):
        _validate({"split": split, "small": small})
        self.documents, questions = self._read(root)
        selected = [q for q in questions if q.tags["split"] == split]
        self.questions = selected[:50] if small else selected

    def load(self) -> list[Document]:
        return list(self.documents)

    def load_questions(self) -> list[Question]:
        return list(self.questions)


class HotpotQA(_Dataset):
    def _read(self, root):
        data = (root / "hotpot.json").read_bytes()
        verify(data, SAMPLE_HASH, "hotpot.json")
        return _hotpot(json.loads(data))


def _hotpot(rows):
    documents = {}
    questions = []
    for index, row in enumerate(rows):
        context = row["context"]
        paragraphs = dict(zip(context["title"], context["sentences"], strict=True))
        for title, sentences in paragraphs.items():
            if title not in documents:
                documents[title] = Document(
                    "hotpotqa/" + title, "".join(sentences), title
                )
        facts = row["supporting_facts"]
        spans = []
        for title, n in zip(facts["title"], facts["sent_id"], strict=True):
            sentences = paragraphs[title]
            start = sum(map(len, sentences[:n]))
            spans.append(Span(documents[title].id, start, start + len(sentences[n])))
        tags = {
            "dataset": "hotpotqa",
            "split": "dev" if index < 200 else "test",
            "kind": row["type"],
        }
        questions.append(
            Question(row["id"], row["question"], row["answer"], tuple(spans), tags)
        )
    return list(documents.values()), questions


class Kubernetes(_Dataset):
    def _read(self, root):
        documents = []
        boundaries = {}
        for name, source in SOURCES.items():
            if not name.endswith(".md"):
                continue
            data = (root / name).read_bytes()
            verify(data, source["sha256"], name)
            text = data.decode()
            page = Path(name).stem
            documents.append(Document(page, text, source["url"]))
            offsets = [0]
            for line in text.splitlines(keepends=True):
                offsets.append(offsets[-1] + len(line))
            boundaries[page] = offsets

        questions = []
        for row in _rows("questions.csv"):
            page = row["page"]
            offsets = boundaries[page]
            start = offsets[int(row["first"]) - 1]
            end = offsets[int(row["last"])]
            tags = {"dataset": "docs", "split": row["split"], "kind": "lookup"}
            questions.append(
                Question(
                    f"{page}-{row['first']}",
                    row["question"],
                    row["answer"],
                    (Span(page, start, end),),
                    tags,
                )
            )
        # Distribute the small sample across pages and passage positions.
        questions.sort(key=lambda q: sha256(q.id.encode()).digest())
        return documents, questions


def register_datasets(registry: Registry):
    for name, cls in (("docs", Kubernetes), ("hotpotqa", HotpotQA)):
        registry.register(
            "dataset",
            name,
            Variant(
                cls,
                {"split": str, "small": bool},
                required_params=frozenset({"split"}),
                validate=_validate,
            ),
        )
