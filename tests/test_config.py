import json
import pickle
from copy import deepcopy
from dataclasses import asdict

import pytest

from ragkit.core.config import ConfigError, load_config
from ragkit.core.registry import Registry, Variant
from ragkit.core.types import Document, Reply, Run, Step, Trace, Usage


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
        requires={"model:tools"},
    )
    add(
        "model",
        "chat",
        parameters={
            "thinking": bool,
            "temperature": float,
            "effort": str,
            "max_tokens": int,
        },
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

    def validate_fixed(block):
        if not 0 <= block.get("overlap", 0) < block["size"]:
            raise ValueError("ingest.chunker.overlap must be smaller than size")

    add(
        "ingest.chunker",
        "fixed",
        parameters={"size": int, "overlap": int},
        required_params={"size"},
        validate=validate_fixed,
    )
    add(
        "eval.judge",
        "chat",
        parameters={"temperature": float, "thinking": bool},
        provides={"tools"},
    )
    add("model", "plain")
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
        ("model: {name: chat, thinking: false, effort: high}", "effort"),
        ("model: {name: chat, temperature: 0.7}", "temperature"),
        ("eval: {judge: {name: chat, temperature: 0.7}}", "temperature"),
        ("model: {name: chat, thinking: false, temperature: .nan}", "temperature"),
        ("model: {name: chat, thinking: false, temperature: 9}", "temperature"),
        ("model: {name: chat, thinking: false, temperature: -1}", "temperature"),
        ("model: {name: chat, max_tokens: -5}", "max_tokens"),
        ("retrieve: {retriever: {name: vector, k: 0}}", "positive"),
        ("ingest: {chunker: {name: fixed, size: 10, overlap: 50}}", "overlap"),
        ("eval: {repeats: 0}", "repeats"),
        ("retrieve: {context_tokens: -1}", "context_tokens"),
        ("retrieve: {}\nretrieve: {}", "Duplicate"),
        ("model: {name: chat, name: plain}", "Duplicate"),
        (
            "pipeline: {name: agent, max_steps: 2}\nmodel: {name: plain}\neval: {judge: {name: chat}}",
            "model:tools, selected model=plain",
        ),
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
        (
            "pipeline: {name: cache}\ningest: {chunker: {name: fixed, size: 10}}",
            "chunker",
        ),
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
    with pytest.raises(ConfigError, match=error):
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


@pytest.mark.parametrize("unsupported", [list[str], float | None])
def test_invalid_schema(unsupported):
    with pytest.raises(TypeError, match="plain class"):
        Registry().register("model", "chat", Variant(Fake, {"param": unsupported}))


def test_run_serialization():
    reply = Reply(
        "Blue",
        Usage(),
        logprobs=({"token": "Blue", "logprob": -0.1},),
        finish_reason="stop",
        system_fingerprint="sample",
    )
    trace = Trace((Step("model", {}, {"reply": reply}, reply.usage),))
    run = Run(
        {"model": {"name": "chat"}},
        {},
        7,
        {"q": trace},
        {"q": {"recall": 1.0}},
        Usage(),
    )
    assert deepcopy(run) == run
    assert pickle.loads(pickle.dumps(run)) == run
    data = json.loads(json.dumps(asdict(run)))
    assert (
        data["traces"]["q"]["steps"][0]["outputs"]["reply"]["logprobs"][0]["token"]
        == "Blue"
    )
    assert json.loads(json.dumps(run.config)) == {"model": {"name": "chat"}}
