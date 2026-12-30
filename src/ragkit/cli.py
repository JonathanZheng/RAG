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
from ragkit.core.types import Query, Run, Trace, Usage
from ragkit.eval.datasets import register_datasets
from ragkit.eval.metrics import evaluate
from ragkit.eval.metrics import retrieval as score_retrieval
from ragkit.generate.prompting import (
    ChainOfThought,
    ChainOfVerification,
    FewShot,
    SelfConsistency,
    ZeroShot,
)
from ragkit.index.keyword import KeywordIndex, bm25, jaccard
from ragkit.index.local import BGE, MiniLM, VectorIndex, cosine, dot, euclidean
from ragkit.index.rows import cached_build
from ragkit.ingest.chunkers import register_chunkers
from ragkit.ingest.cleaners import register_cleaners
from ragkit.pipelines.baseline import Baseline, RecordingClient
from ragkit.pipelines.react import ReAct
from ragkit.retrieve.fusion import RRF, Hybrid, MultiQuery, Transformed
from ragkit.retrieve.vector import VectorRetriever


def registry():
    r = Registry()
    register_models(r)
    register_datasets(r)
    register_cleaners(r)
    register_chunkers(r)
    r.register("index.embedder", "bge_small_en_v1_5", Variant(BGE))
    r.register("index.embedder", "minilm_l6_v2", Variant(MiniLM))
    r.register("index.store", "memory", Variant(VectorIndex))
    dense = {"cosine": cosine, "dot": dot, "euclidean": euclidean}
    for name, metric in {**dense, "bm25": bm25, "jaccard": jaccard}.items():
        r.register("index.similarity", name, Variant(metric))
    r.register("retrieve.fusion", "rrf", Variant(RRF))
    r.register(
        "retrieve.transforms",
        "multi_query",
        Variant(
            MultiQuery,
            {"n": int},
            frozenset({"n"}),
            requires=frozenset({"retrieve.fusion"}),
        ),
    )
    for name in ("vector", "keyword", "hybrid"):
        needs = set() if name == "keyword" else {"index.embedder"}
        if name == "hybrid":
            needs.add("retrieve.fusion")
        r.register(
            "retrieve.retriever",
            name,
            Variant(
                Hybrid if name == "hybrid" else VectorRetriever,
                {"k": int},
                frozenset({"k"}),
                requires=frozenset(needs),
                excludes=frozenset({"index.embedder"})
                if name == "keyword"
                else frozenset(),
                similarities=frozenset(
                    {"bm25", "jaccard"} if name == "keyword" else dense
                ),
            ),
        )
    r.register("generate", "direct", Variant(ZeroShot))
    r.register("generate", "zero_shot", Variant(ZeroShot))
    r.register("generate", "few_shot", Variant(FewShot))
    r.register("generate", "chain_of_thought", Variant(ChainOfThought))
    r.register("generate", "chain_of_verification", Variant(ChainOfVerification))
    r.register(
        "generate",
        "self_consistency",
        Variant(
            SelfConsistency, {"n": int}, requires=frozenset({"positive_temperature"})
        ),
    )
    common = {"dataset", "model", "generate", "seed"}
    unsupported = {"eval", "retrieve.context_tokens"}
    retrieval = common | {
        "ingest.chunker",
        "index.similarity",
        "index.store",
        "retrieve.retriever",
    }
    r.register(
        "pipeline",
        "react",
        Variant(
            ReAct,
            {"max_steps": int},
            frozenset({"max_steps"}),
            requires=frozenset(retrieval | {"model:tools"}),
            excludes=frozenset(unsupported),
        ),
    )
    r.register(
        "pipeline",
        "naive",
        Variant(
            Baseline, requires=frozenset(retrieval), excludes=frozenset(unsupported)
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


def execute(config, dataset, client, embedder=None, *, score=False):
    transform_client = None
    retriever = None
    k = 0
    indexing = 0
    r = registry()
    recipe = config["pipeline"].copy()
    pipeline_type = r.lookup("pipeline", recipe.pop("name")).implementation
    if "retrieve" in config:
        start = perf_counter()

        def component(slot, block):
            params = block.copy()
            return r.lookup(slot, params.pop("name")).implementation(**params)

        ingest = config["ingest"]
        cleaners = [
            component("ingest.cleaners", block) for block in ingest.get("cleaners", [])
        ]
        chunker = component("ingest.chunker", ingest["chunker"])
        chunks = []
        originals = {d.id: d for d in dataset.load()}
        documents = {}
        for doc in originals.values():
            for cleaner in cleaners:
                doc = cleaner.clean(doc)
            documents[doc.id] = doc
            chunks.extend(chunker.chunk(doc))
        settings = config["index"]
        retrieval = config["retrieve"]
        mode = retrieval["retriever"]["name"]
        metric = r.lookup("index.similarity", settings["similarity"]).implementation
        fusion = (
            component("retrieve.fusion", retrieval["fusion"])
            if "fusion" in retrieval
            else None
        )
        if mode != "keyword":
            injected = embedder is not None
            if not injected:
                embedder = component("index.embedder", settings["embedder"])
            vector = VectorIndex(embedder, metric)
            if injected:
                vector.build(chunks)
            else:
                cached_build(
                    vector, chunks, list(originals.values()), config, dense=True
                )
        if mode != "vector":
            keyword = KeywordIndex(metric if mode == "keyword" else bm25)
            cached_build(keyword, chunks, list(originals.values()), config, dense=False)
        factory = r.lookup("retrieve.retriever", mode).implementation
        if mode == "hybrid":
            retriever = factory(vector, keyword, fusion)
        else:
            retriever = factory(keyword if mode == "keyword" else vector)
        if retrieval.get("transforms"):
            transform_client = RecordingClient(client, "multi_query")
            transforms = [
                r.lookup("retrieve.transforms", block["name"]).implementation(
                    transform_client, block["n"]
                )
                for block in retrieval["transforms"]
            ]
            retriever = Transformed(retriever, transforms, fusion)
        indexing = perf_counter() - start
        k = config["retrieve"]["retriever"]["k"]
    generation = config["generate"].copy()
    generator = r.lookup("generate", generation.pop("name")).implementation
    pipeline = pipeline_type(
        client,
        retriever,
        k,
        transform_client,
        generator=lambda recorder: generator(recorder, **generation),
        **recipe,
    )
    traces = {}
    scores = {}
    if score:
        config = dict(config, eval={"judge": "llm/v2"})
    complete = False
    try:
        for question in dataset.load_questions():
            try:
                answer, trace = pipeline.run(Query(question.question))
            finally:
                traces[question.id] = Trace(tuple(pipeline.steps))
            if score:
                metrics = (
                    score_retrieval(question, trace, originals, documents, chunks)
                    if retriever
                    else {}
                )
                passages = trace.steps[-1].inputs["passages"]
                judge = RecordingClient(client, "judge")
                try:
                    scores[question.id] = metrics | evaluate(
                        question, answer, passages, judge
                    )
                finally:
                    traces[question.id] = Trace((*trace.steps, *judge.steps))
        complete = True
    finally:
        path = _save_run(config, traces, indexing, complete, scores)
    return path


def _save_run(config, traces, indexing, complete, scores):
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
        scores,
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
    parser.add_argument("--score", action="store_true")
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
    print(execute(config, source, client, score=args.score))
