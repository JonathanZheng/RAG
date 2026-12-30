from hashlib import sha256

import pytest

from ragkit.core.config import ConfigError, load_config
from ragkit.core.registry import Registry, Variant
from ragkit.eval import datasets as ds


def test_pooled_sentences():
    row = {
        "id": "a",
        "type": "bridge",
        "question": "Where?",
        "answer": "Here",
        "context": {
            "title": ["A", "B", "C"],
            "sentences": [["é.", " Here."], ["Why?"], ["Other."]],
        },
        "supporting_facts": {"title": ["A", "B"], "sent_id": [1, 0]},
    }
    docs, questions = ds._hotpot([row, dict(row, id="b")])
    assert len(docs) == 3
    assert questions[0].gold_answer == "Here"
    texts = {d.id: d.text for d in docs}
    assert [texts[s.document_id][s.start : s.end] for s in questions[0].gold_spans] == [
        " Here.",
        "Why?",
    ]


def test_pages(tmp_path, monkeypatch):
    # Exercise the complete question file against synthetic Unicode lines.
    data = "".join(f"é{i}\n" for i in range(1, 1500)).encode()
    for name, source in ds.SOURCES.items():
        if name.endswith(".md"):
            (tmp_path / name).write_bytes(data)
            monkeypatch.setitem(source, "sha256", sha256(data).hexdigest())
    dev = ds.Kubernetes("dev", root=tmp_path)
    test = ds.Kubernetes("test", root=tmp_path)
    small = ds.Kubernetes("dev", small=True, root=tmp_path)
    assert small.load() == dev.load() == test.load()
    assert len(dev.load_questions()) == len(test.load_questions()) == 100
    assert small.load_questions() == dev.load_questions()[:50]
    for left in dev.load_questions():
        for right in test.load_questions():
            a, b = left.gold_spans[0], right.gold_spans[0]
            if a.document_id == b.document_id:
                assert a.end <= b.start or b.end <= a.start, (left.id, right.id)

    questions = dev.load_questions() + test.load_questions()
    assert len({q.id for q in questions}) == len({q.question for q in questions}) == 200
    docs = {d.id: d.text for d in dev.load()}
    for q in questions:
        (span,) = q.gold_spans
        assert q.gold_answer and 0 <= span.start < span.end <= len(
            docs[span.document_id]
        )
        assert docs[span.document_id][span.start : span.end].startswith(
            "é" + q.id.split("-")[-1] + "\n"
        )
    memory = next(q for q in test.load_questions() if q.id == "volumes-250")
    (span,) = memory.gold_spans
    assert (
        docs[span.document_id][span.start : span.end]
        == "é250\né251\né252\né253\né254\n"
    )

    (tmp_path / "cron-jobs.md").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum"):
        ds.Kubernetes("dev", root=tmp_path)


@pytest.mark.parametrize("name", ["docs", "hotpotqa"])
def test_selection(tmp_path, name):
    registry = Registry()
    registry.register("pipeline", "fake", Variant(object))
    ds.register_datasets(registry)
    path = tmp_path / "run.yaml"
    for split in ("dev", "test", "unknown"):
        path.write_text(
            f"pipeline: {{name: fake}}\ndataset: {{name: {name}, split: {split}, small: true}}"
        )
        if split == "dev":
            assert load_config(path, registry)["dataset"]["small"]
        else:
            with pytest.raises(ConfigError, match="dataset"):
                load_config(path, registry)


def test_hotpot_splits(tmp_path, monkeypatch):
    import json

    rows = [
        {
            "id": str(i),
            "type": "comparison",
            "question": str(i),
            "answer": "yes",
            "context": {"title": ["A"], "sentences": [["Evidence"]]},
            "supporting_facts": {"title": ["A"], "sent_id": [0]},
        }
        for i in range(400)
    ]
    data = json.dumps(rows).encode()
    monkeypatch.setattr(ds, "SAMPLE_HASH", sha256(data).hexdigest())
    (tmp_path / "hotpot.json").write_bytes(data)
    dev = ds.HotpotQA("dev", root=tmp_path).load_questions()
    test = ds.HotpotQA("test", root=tmp_path).load_questions()
    assert len(dev) == len(test) == 200
    assert not {q.id for q in dev} & {q.id for q in test}
    assert ds.HotpotQA("dev", small=True, root=tmp_path).load_questions() == dev[:50]
