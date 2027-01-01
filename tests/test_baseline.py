import json
import sys
from pathlib import Path

import pytest

from ragkit.cli import execute, main, registry
from ragkit.core.config import ConfigError, load_config
from ragkit.core.models import FakeClient
from ragkit.core.types import Document, Query, Question, Reply, Usage
from ragkit.eval.datasets import HotpotQA
from ragkit.index.local import VectorIndex
from ragkit.ingest.fixed import Fixed

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class Data:
    def load(self):
        return [Document("a", "rain", "source"), Document("b", "sun", "source")]

    def load_questions(self):
        return [
            Question(str(i), text, "hidden", (), {})
            for i, text in enumerate(["sun", "rain"])
        ]


class Embedder:
    def embed(self, texts, kind):
        return [[float(t == "sun"), float(t != "sun")] for t in texts]


def test_chunk_coordinates():
    chunks = Fixed(3, 1).chunk(Document("a", "abcde", "s", offsets=(2, 3, 5, 6, 7)))
    assert [(c.text, c.span.start, c.span.end) for c in chunks] == [
        ("abc", 2, 6),
        ("cde", 5, 8),
    ]


def test_distinct_best_scores():
    from dataclasses import replace

    index = VectorIndex(Embedder())
    a, b = [Fixed(8, 0).chunk(d)[0] for d in Data().load()]
    index.build(
        [
            replace(a, search_texts=("rain", "sun", "sun")),
            replace(b, search_texts=("rain",)),
        ]
    )
    assert [hit.chunk.id for hit in index.search(Query("sun"), 2)] == [a.id, b.id]
    index.remove(["a"])
    assert index.search(Query("sun"), 1)[0].chunk.id == b.id
    index.build([])
    assert index.search(Query("sun"), 1) == []


@pytest.mark.parametrize("name", ["base", "no_retrieval"])
def test_run(name, tmp_path, monkeypatch):
    config = load_config(CONFIGS / f"{name}.yaml", registry())
    monkeypatch.chdir(tmp_path)
    client = FakeClient(
        [
            Reply(
                text,
                Usage(input_tokens=3),
                reasoning="private",
                system_fingerprint="v1",
            )
            for text in ("first", "second")
        ]
    )
    data = Data()
    if name == "no_retrieval":
        data.load = lambda: pytest.fail("loaded documents")
    result = json.loads(execute(config, data, client, Embedder()).read_text())
    assert result["config"] == config
    assert result["complete"] is True
    assert result["totals"]["input_tokens"] == 6
    for i, text in enumerate(("first", "second")):
        steps = result["traces"][str(i)]["steps"]
        prompt = json.loads(client.calls[i][0][-1]["content"])
        assert "hidden" not in str(prompt)
        if name == "base":
            assert (
                steps[0]["outputs"]["ranked"][0]["chunk"]["text"]
                == prompt["question"]
                == prompt["passages"][0]
            )
        else:
            assert len(steps) == 2 and "passages" not in prompt
        assert steps[-2]["outputs"]["reply"]["reasoning"] == "private"
        assert steps[-2]["outputs"]["reply"]["system_fingerprint"] == "v1"
        assert steps[-1]["outputs"]["answer"]["text"] == text


def test_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(HotpotQA, "_read", lambda self, root: ([], []))
    Path("fake.yaml").write_text(
        "dataset: {name: hotpotqa, split: dev}\nseed: 0\nmodel: {name: fake}\ngenerate: {name: direct}\npipeline: {name: no_retrieval}\n"
    )
    monkeypatch.setattr(sys, "argv", ["ragkit", "fake.yaml", "--limit-usd", "0"])
    main()
    assert Path(capsys.readouterr().out.strip()).is_file()


@pytest.mark.parametrize(
    "override",
    [
        "pipeline: {name: no_retrieval}",
        "index: null",
        "ingest: {chunker: {overlap: 800}}",
    ],
)
def test_invalid_baseline(tmp_path, override):
    path = tmp_path / "bad.yaml"
    path.write_text(f"extends: {CONFIGS / 'base.yaml'}\n{override}")
    with pytest.raises(ConfigError):
        load_config(path, registry())


def test_failed_question_preserves_paid_work(tmp_path, monkeypatch):
    config = load_config(CONFIGS / "base.yaml", registry())
    monkeypatch.chdir(tmp_path)
    usage = Usage(input_tokens=7, output_tokens=3, cost=0.00001, billed_cost=0.000005)
    client = FakeClient([Reply("first", usage)])
    with pytest.raises(RuntimeError, match="script exhausted"):
        execute(config, Data(), client, Embedder())
    (path,) = Path("runs").glob("*/run.json")
    result = json.loads(path.read_text())
    assert result["complete"] is False
    assert [s["component"] for s in result["traces"]["1"]["steps"]] == ["retrieve"]
    assert result["traces"]["0"]["steps"][-1]["outputs"]["answer"]["text"] == "first"
    assert result["totals"]["cost"] == usage.cost
    assert result["totals"]["billed_cost"] == usage.billed_cost
    assert result["totals"]["input_tokens"] == 7


def test_preflight_before_dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(HotpotQA, "_read", lambda *_: pytest.fail("loaded dataset"))
    monkeypatch.setattr(
        sys, "argv", ["ragkit", str(CONFIGS / "base.yaml"), "--limit-usd", "0"]
    )
    with pytest.raises(RuntimeError, match="Required headroom"):
        main()


@pytest.mark.parametrize("name", ["fixed", "recursive", "document"])
def test_configured_ingest(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path("ingest.yaml")
    path.write_text(f"""extends: {CONFIGS / "base.yaml"}
ingest:
  cleaners:
    - {{name: whitespace}}
    - {{name: boilerplate, lines: [footer]}}
    - {{name: tagging, tags: [guide], labels: {{topic: weather}}}}
  chunker: {{name: {name}}}
""")
    config = load_config(path, registry())
    data = Data()
    data.load = lambda: [Document("a", " footer  \nintro\n# Sun", "source")]
    client = FakeClient([Reply("first", Usage()), Reply("second", Usage())])
    result = json.loads(execute(config, data, client, Embedder()).read_text())
    ranked = result["traces"]["0"]["steps"][0]["outputs"]["ranked"]
    chunks = [hit["chunk"] for hit in ranked]
    assert [c["text"] for c in chunks] == (
        ["intro\n", "# Sun"] if name == "document" else ["intro\n# Sun"]
    )
    assert chunks[0]["span"]["start"] == 10
    assert chunks[0]["metadata"]["tags"] == ["guide"]


@pytest.mark.parametrize("react", [False, True])
def test_interrupted_generation(tmp_path, monkeypatch, react):
    config = load_config(CONFIGS / "experiments/self_consistency.yaml", registry())
    monkeypatch.chdir(tmp_path)
    replies = []
    expected = ["retrieve", "generate"]
    if react:
        config["pipeline"] = {"name": "react", "max_steps": 2}
        replies.append(Reply("DONE", Usage(input_tokens=8)))
        expected.insert(1, "react")
    replies.append(Reply("first", Usage(input_tokens=42, billed_cost=0.001)))
    with pytest.raises(RuntimeError, match="script exhausted"):
        execute(config, Data(), FakeClient(replies), Embedder())
    (path,) = Path("runs").glob("*/run.json")
    result = json.loads(path.read_text())
    assert not result["complete"]
    assert [step["component"] for step in result["traces"]["0"]["steps"]] == expected
    assert result["totals"]["input_tokens"] == (50 if react else 42)
    assert result["totals"]["billed_cost"] == 0.001


def test_readme_variant_switch(tmp_path):
    section = (CONFIGS.parent / "README.md").read_text().split("### Switch variants")[1]
    example = section.split("```yaml\n")[1].split("```")[0]
    for name in ("base", "experiments/hybrid"):
        path = tmp_path / f"{name}.yaml"
        path.parent.mkdir(exist_ok=True)
        path.write_text((CONFIGS / f"{name}.yaml").read_text())
    custom = tmp_path / "experiments/custom.yaml"
    custom.write_text(example)
    config = load_config(custom, registry())
    assert config["retrieve"]["retriever"] == {"name": "hybrid", "k": 10}
    assert config["retrieve"]["fusion"]["name"] == "rrf"
    assert (
        config["dataset"] == load_config(CONFIGS / "base.yaml", registry())["dataset"]
    )
