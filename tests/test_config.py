import pytest

from ragkit.core.config import load_config
from ragkit.core.registry import Registry, Variant
from ragkit.core.types import Document


class Fake:
    def __init__(self):
        pytest.fail("Validation constructed a component")


@pytest.fixture
def registry():
    r = Registry()

    def add(slot, name, **kwargs):
        r.register(slot, name, Variant(Fake, **kwargs))

    add("pipeline", "basic")
    add("pipeline", "none", excludes={"index", "retrieve", "ingest"})
    add("pipeline", "cache", excludes={"index", "retrieve", "ingest.chunker"})
    add(
        "pipeline",
        "agent",
        parameters={"max_steps": int},
        required_params={"max_steps"},
        requires={"tools"},
    )
    add(
        "model",
        "chat",
        parameters={"thinking": bool, "temperature": float, "effort": str},
        provides={"tools"},
    )
    add("retrieve.transforms", "hyde", requires={"vector"})
    add("retrieve.transforms", "multi", requires={"retrieve.fusion"})
    add("retrieve.retriever", "vector", parameters={"k": int}, provides={"vector"})
    add("retrieve.retriever", "keyword")
    add("retrieve.retriever", "hybrid", requires={"retrieve.fusion"})
    add("retrieve.retriever", "parent", requires={"parents"})
    add("retrieve.retriever", "tree", requires={"structure"})
    add("retrieve.fusion", "rrf")
    add("index.similarity", "jaccard", requires={"token_sets"})
    add("index.similarity", "cosine")
    add("index.store", "db", similarities={"cosine"})
    add("ingest.chunker", "fixed")
    add("guards", "citations", requires={"cited_ids"})
    add("generate", "sample", requires={"positive_temperature"})
    add("generate.context_format", "plain")
    return r


def test_extends(tmp_path, registry):
    (tmp_path / "base.yaml").write_text("""
pipeline: {name: basic}
model: {name: chat, thinking: false, temperature: 0.0}
retrieve:
  retriever: {name: vector, k: 3}
  transforms: [{name: hyde}]
  fusion: {name: rrf}
""")
    path = tmp_path / "experiments" / "change.yaml"
    path.parent.mkdir()
    path.write_text("""
extends: ../base.yaml
model: {thinking: true, effort: high, temperature: null}
retrieve:
  retriever: {name: hybrid}
  transforms: [{name: multi}]
""")
    resolved = load_config(path, registry)
    assert resolved["model"] == {"name": "chat", "thinking": True, "effort": "high"}
    assert resolved["retrieve"] == {
        "retriever": {"name": "hybrid"},
        "transforms": [{"name": "multi"}],
        "fusion": {"name": "rrf"},
    }
    assert registry.lookup("retrieve.retriever", "hybrid").implementation is Fake


@pytest.mark.parametrize(
    "settings,error",
    [
        ("unknown: 1", "unknown"),
        ("unknown: null", "unknown"),
        ("seed: true", "seed"),
        ("pipeline: {name: bogus}", "bogus"),
        ("model: {name: chat, api_key: invalid}", "model.api_key"),
        ("model: {name: chat, thinking: true, temperature: 0.1}", "temperature"),
        ("model: {name: chat, effort: high}", "effort"),
        (
            "retrieve: {transforms: [{name: hyde}], retriever: {name: keyword}}",
            "vector",
        ),
        ("retrieve: {transforms: [{name: multi}]}", "fusion"),
        ("retrieve: {retriever: {name: hybrid}}", "fusion"),
        ("retrieve: {retriever: {name: parent}}", "parents"),
        ("retrieve: {retriever: {name: tree}}", "structure"),
        ("index: {similarity: jaccard}", "token_sets"),
        ("index: {store: {name: db}, similarity: jaccard}", "db conflicts"),
        ("guards: [{name: citations}]", "cited_ids"),
        (
            "generate: {name: sample, context_format: {name: plain}}",
            "positive_temperature",
        ),
        ("pipeline: {name: none}\nindex: {}", "index"),
        ("pipeline: {name: cache}\ningest: {chunker: {name: fixed}}", "chunker"),
        ("pipeline: {name: agent}", "max_steps"),
        ("pipeline: {name: agent, max_steps: 0}", "positive"),
        ("pipeline: {name: agent, max_steps: 2}", "tools"),
        ("extends: test.yaml", "Circular"),
    ],
)
def test_invalid(tmp_path, registry, settings, error):
    path = tmp_path / "test.yaml"
    path.write_text(
        ("" if settings.startswith("pipeline") else "pipeline: {name: basic}\n")
        + settings
    )
    with pytest.raises(ValueError, match=error):
        load_config(path, registry)


def test_document():
    metadata = {"tags": ["a"]}
    doc = Document("d", "abc", "test", metadata)
    metadata["tags"].append("b")
    assert doc.metadata["tags"] == ("a",)
    assert doc.offsets == (0, 1, 2)
    with pytest.raises(TypeError):
        doc.metadata["key"] = 1
    with pytest.raises(ValueError):
        Document("d", "abc", "test", offsets=(0,))


def test_model_settings(tmp_path, registry):
    path = tmp_path / "test.yaml"
    path.write_text("""
pipeline: {name: agent, max_steps: 2}
model: {name: chat, thinking: false, temperature: 0, effort: null}
""")
    assert load_config(path, registry)["model"] == {
        "name": "chat",
        "thinking": False,
        "temperature": 0,
    }
