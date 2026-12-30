import argparse
import json
import subprocess
from dataclasses import asdict, fields
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from ragkit.core.config import load_config
from ragkit.core.models import SpendingLimit, register_models
from ragkit.core.registry import Registry, Variant
from ragkit.core.types import Query, Run, Usage
from ragkit.eval.datasets import register_datasets
from ragkit.index.local import BGE, VectorIndex, cosine
from ragkit.ingest.chunkers import register_chunkers
from ragkit.ingest.cleaners import register_cleaners
from ragkit.pipelines.baseline import Baseline, Direct
from ragkit.retrieve.vector import VectorRetriever


def registry():
    r = Registry()
    register_models(r)
    register_datasets(r)
    register_cleaners(r)
    register_chunkers(r)
    r.register("index.embedder", "bge_small_en_v1_5", Variant(BGE))
    r.register(
        "index.store",
        "memory",
        Variant(VectorIndex, similarities=frozenset({"cosine"})),
    )
    r.register("index.similarity", "cosine", Variant(cosine))
    r.register(
        "retrieve.retriever",
        "vector",
        Variant(VectorRetriever, {"k": int}, frozenset({"k"})),
    )
    r.register("generate", "direct", Variant(Direct))
    common = {"dataset", "model", "generate", "seed"}
    unsupported = {"eval", "retrieve.context_tokens"}
    r.register(
        "pipeline",
        "naive",
        Variant(
            Baseline,
            requires=frozenset(
                common
                | {
                    "ingest.chunker",
                    "index.embedder",
                    "index.store",
                    "retrieve.retriever",
                }
            ),
            excludes=frozenset(unsupported),
        ),
    )
    r.register(
        "pipeline",
        "no_retrieval",
        Variant(
            Baseline,
            requires=frozenset(common),
            excludes=frozenset(unsupported | {"ingest", "index", "retrieve"}),
        ),
    )
    return r


def execute(config, dataset, client, embedder=None):
    retriever = None
    k = 0
    indexing = 0
    if config["pipeline"]["name"] == "naive":
        start = perf_counter()
        r = registry()

        def component(slot, block):
            params = block.copy()
            return r.lookup(slot, params.pop("name")).implementation(**params)

        ingest = config["ingest"]
        cleaners = [
            component("ingest.cleaners", block) for block in ingest.get("cleaners", [])
        ]
        chunker = component("ingest.chunker", ingest["chunker"])
        chunks = []
        for doc in dataset.load():
            for cleaner in cleaners:
                doc = cleaner.clean(doc)
            chunks.extend(chunker.chunk(doc))
        index = VectorIndex(embedder if embedder is not None else BGE())
        index.build(chunks)
        retriever = VectorRetriever(index)
        indexing = perf_counter() - start
        k = config["retrieve"]["retriever"]["k"]
    pipeline = Baseline(client, retriever, k)
    traces = {}
    complete = False
    try:
        for question in dataset.load_questions():
            _, traces[question.id] = pipeline.run(Query(question.question))
        complete = True
    finally:
        path = _save_run(config, traces, indexing, complete)
    return path


def _save_run(config, traces, indexing, complete):
    totals = Usage(
        **{
            field.name: sum(
                getattr(step.usage, field.name)
                for trace in traces.values()
                for step in trace.steps
            )
            for field in fields(Usage)
        }
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True
    ).stdout.strip()
    run = Run(
        config,
        {"commit": commit or "unknown", "date": datetime.now(UTC).isoformat()},
        config["seed"],
        traces,
        {},
        totals,
    )
    folder = Path("runs") / uuid4().hex
    folder.mkdir(parents=True)
    path = folder / "run.json"
    path.write_text(
        json.dumps(
            {**asdict(run), "complete": complete, "indexing_seconds": indexing},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf8",
    )
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--limit-usd", required=True)
    args = parser.parse_args()
    r = registry()
    config = load_config(args.config, r)
    model = config["model"].copy()
    name = model.pop("name")
    if name == "deepseek":
        model["limit"] = SpendingLimit(args.limit_usd)
    client = r.lookup("model", name).implementation(**model)
    if name == "deepseek":
        client.preflight()
    dataset = config["dataset"].copy()
    source = r.lookup("dataset", dataset.pop("name")).implementation(**dataset)
    print(execute(config, source, client))
