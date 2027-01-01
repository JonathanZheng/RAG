import argparse
import json
import subprocess
from dataclasses import asdict, fields
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from ragkit.core.config import load_config
from ragkit.core.models import SpendingLimit, cache_report, register_models
from ragkit.core.registry import Registry, Variant
from ragkit.core.types import Chunk, Query, Run, Scored, Span, Trace, Usage
from ragkit.eval.attacks import Attacks
from ragkit.eval.datasets import register_datasets
from ragkit.eval.metrics import evaluate
from ragkit.eval.metrics import retrieval as score_retrieval
from ragkit.generate.grounded import Grounded
from ragkit.generate.prompting import (
    ChainOfThought,
    ChainOfVerification,
    FewShot,
    SelfConsistency,
    ZeroShot,
)
from ragkit.guard.checks import CANARY, Moderation, Monitor, Validation
from ragkit.index.chroma import ChromaIndex
from ragkit.index.keyword import KeywordIndex, bm25, jaccard
from ragkit.index.local import BGE, MiniLM, VectorIndex, cosine, dot, euclidean
from ragkit.index.rows import cached_build
from ragkit.ingest.chunkers import register_chunkers
from ragkit.ingest.cleaners import register_cleaners
from ragkit.judge.anyjev import AnyJev
from ragkit.pipelines.adaptive import Adaptive, Corrective, Flare, SelfRAG
from ragkit.pipelines.baseline import Baseline, RecordingClient
from ragkit.pipelines.planning import Agent, Plan
from ragkit.pipelines.react import ReAct
from ragkit.pipelines.structured import CacheApproximation, Graph, Tree
from ragkit.retrieve.fusion import RRF, Hybrid, MultiQuery, Transformed
from ragkit.retrieve.stages import Hierarchical, register_stages
from ragkit.retrieve.vector import VectorRetriever


def registry():
    r = Registry()
    register_models(r)
    register_datasets(r)
    r.register("dataset", "attacks", Variant(Attacks))
    r.register("guards", "validation", Variant(Validation))
    r.register("guards", "monitor", Variant(Monitor))
    r.register("guards", "moderation", Variant(Moderation))
    register_cleaners(r)
    register_chunkers(r)
    register_stages(r)
    r.register("index.embedder", "bge_small_en_v1_5", Variant(BGE))
    r.register("index.embedder", "minilm_l6_v2", Variant(MiniLM))
    r.register(
        "index.store", "memory", Variant(VectorIndex, provides=frozenset({"memory"}))
    )
    r.register(
        "index.store",
        "chroma",
        Variant(
            ChromaIndex,
            similarities=frozenset({"cosine"}),
            requires=frozenset({"index.embedder"}),
        ),
    )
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
    for name in ("vector", "keyword", "hybrid", "hierarchical", "small_to_big"):
        params = {"k": int}
        needs = set() if name == "keyword" else {"index.embedder"}
        if name == "hierarchical":
            needs.update({"ingest.chunker:sections", "index.store:memory"})
            params["n"] = int
        if name == "small_to_big":
            needs.add("ingest.chunker:parents")
        if name == "hybrid":
            needs.add("retrieve.fusion")
        r.register(
            "retrieve.retriever",
            name,
            Variant(
                {"hybrid": Hybrid, "hierarchical": Hierarchical}.get(
                    name, VectorRetriever
                ),
                params,
                frozenset(params),
                provides=frozenset({"dense_only"}) if name == "vector" else frozenset(),
                requires=frozenset(needs),
                excludes=frozenset({"index.embedder"})
                if name == "keyword"
                else frozenset(),
                similarities=frozenset(
                    {"bm25", "jaccard"} if name == "keyword" else dense
                ),
            ),
        )
    for fmt in ("plain", "toon"):
        r.register("generate.context_format", fmt, Variant(str))
    r.register(
        "generate",
        "direct",
        Variant(ZeroShot, {"separate_content": bool}, provides=frozenset({"prefix"})),
    )
    r.register(
        "generate",
        "zero_shot",
        Variant(ZeroShot, {"separate_content": bool}, provides=frozenset({"prefix"})),
    )
    r.register("generate", "grounded", Variant(Grounded))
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
    for name, implementation in (
        ("plan", Plan),
        ("adaptive", Adaptive),
        ("corrective", Corrective),
        ("flare", Flare),
        ("self_rag", SelfRAG),
    ):
        r.register(
            "pipeline",
            name,
            Variant(
                implementation,
                {"max_steps": int},
                frozenset({"max_steps"}),
                requires=frozenset(retrieval),
                excludes=frozenset(unsupported),
            ),
        )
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
    for name in ("agentic", "a_rag"):
        needs = retrieval | {"model:tools"}
        if name == "a_rag":
            needs.add("retrieve.retriever:dense_only")
        r.register(
            "pipeline",
            name,
            Variant(
                Agent,
                {"max_steps": int},
                frozenset({"max_steps"}),
                requires=frozenset(needs),
                excludes=frozenset(unsupported | {"retrieve.transforms"}),
            ),
        )
    r.register(
        "pipeline",
        "graph",
        Variant(
            Baseline, requires=frozenset(retrieval), excludes=frozenset(unsupported)
        ),
    )
    r.register(
        "pipeline",
        "tree",
        Variant(
            Baseline,
            {"k": int},
            frozenset({"k"}),
            requires=frozenset(common | {"ingest.chunker:sections"}),
            excludes=frozenset(
                unsupported
                | {"index", "retrieve", "ingest.enrichers", "ingest.cleaners"}
            ),
        ),
    )
    r.register(
        "pipeline",
        "cache_approximation",
        Variant(
            CacheApproximation,
            requires=frozenset(common | {"generate:prefix"}),
            excludes=frozenset(unsupported | {"ingest", "index", "retrieve"}),
        ),
    )
    return r


def _checked_documents(dataset):
    documents = {}
    for doc in dataset.load():
        if not doc.id.strip() or not doc.text.strip() or doc.id in documents:
            raise ValueError("Expected unique nonempty document IDs and nonblank text")
        documents[doc.id] = doc
    return documents


def _prepare(config, dataset, client, embedder, indexing_steps):
    steps = []
    originals, documents, chunks = {}, {}, []
    processors = []
    compression = None
    retriever = None
    k = 0
    r = registry()
    recipe = config["pipeline"].copy()
    pipeline_type = r.lookup("pipeline", recipe.pop("name")).implementation
    name = config["pipeline"]["name"]
    if name == "tree":
        originals = documents = _checked_documents(dataset)
        chunker = r.lookup(
            "ingest.chunker", config["ingest"]["chunker"]["name"]
        ).implementation()
        chunks = [c for d in documents.values() for c in chunker.chunk(d)]
        retriever = Tree(RecordingClient(client, "generate", steps), documents, chunks)
        k = recipe.pop("k")
    elif name == "cache_approximation":
        recipe["prefix_hits"] = [
            Scored(Chunk(d.id, Span(d.id, 0, len(d.text)), d.text, ()), 1, "prefix")
            for d in _checked_documents(dataset).values()
        ]
    elif "retrieve" in config:

        def component(slot, block):
            params = block.copy()
            return r.lookup(slot, params.pop("name")).implementation(**params)

        ingest = config["ingest"]
        cleaners = [
            component("ingest.cleaners", block) for block in ingest.get("cleaners", [])
        ]
        injected = embedder is not None
        block = ingest["chunker"]
        chunk_revision = None
        if block["name"] == "semantic":
            if not injected:
                embedder = component(
                    "index.embedder",
                    config["index"].get("embedder", {"name": "bge_small_en_v1_5"}),
                )
            chunk_revision = getattr(embedder, "passage_revision", None)
            chunker = component("ingest.chunker", dict(block, embedder=embedder))
        elif block["name"] in ("agentic", "adaptive"):
            chunk_revision = [config["model"], 1]  # Bump on prompt or schema changes.
            recorder = RecordingClient(client, block["name"], indexing_steps)
            chunker = component("ingest.chunker", dict(block, client=recorder))
        else:
            chunker = component("ingest.chunker", block)

        def recorded(slot, block):
            params = block.copy()
            name = params.pop("name")
            recorder = RecordingClient(
                client, name, indexing_steps if slot == "ingest.enrichers" else steps
            )
            return r.lookup(slot, name).implementation(recorder, **params)

        enrichers = [
            recorded("ingest.enrichers", b) for b in ingest.get("enrichers", [])
        ]
        for block in config["retrieve"].get("postprocessors", []):
            processor = component("retrieve.postprocessors", block)
            if block["name"] == "compression":
                compression = processor
            else:
                processors.append(processor)
        originals = _checked_documents(dataset)
        for doc in originals.values():
            for cleaner in cleaners:
                doc = cleaner.clean(doc)
            documents[doc.id] = doc
            sections = chunker.chunk(doc)
            for enricher in enrichers:
                sections = enricher.enrich(doc, sections)
            chunks.extend(sections)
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
            if embedder is None:
                embedder = component("index.embedder", settings["embedder"])
            store = r.lookup("index.store", settings["store"]["name"])
            vector = store.implementation(embedder, metric)
            if injected:
                vector.build(chunks)
            else:
                cached_build(
                    vector,
                    chunks,
                    list(originals.values()),
                    config,
                    dense=True,
                    chunk_revision=chunk_revision,
                )
        if mode in ("keyword", "hybrid") or name == "a_rag":
            keyword = KeywordIndex(metric if mode == "keyword" else bm25)
            cached_build(
                keyword,
                chunks,
                list(originals.values()),
                config,
                dense=False,
                chunk_revision=chunk_revision,
            )
        if name == "a_rag":
            recipe["keyword"] = VectorRetriever(keyword)
        factory = r.lookup("retrieve.retriever", mode).implementation
        if mode == "hybrid":
            retriever = factory(vector, keyword, fusion)
        elif mode == "hierarchical":
            retriever = factory(vector, retrieval["retriever"]["n"])
        else:
            retriever = factory(keyword if mode == "keyword" else vector)
        if retrieval.get("transforms"):
            transforms = [
                recorded("retrieve.transforms", block)
                for block in retrieval["transforms"]
            ]
            retriever = Transformed(retriever, transforms, fusion)
        k = config["retrieve"]["retriever"]["k"]
    generation = config["generate"].copy()
    if fmt := generation.get("context_format"):
        generation["context_format"] = fmt["name"]
    if name == "graph":
        retriever = Graph(retriever, chunks)
    if name == "cache_approximation":
        generation["separate_content"] = True
    generator = r.lookup("generate", generation.pop("name")).implementation
    pipeline = pipeline_type(
        client,
        retriever,
        k,
        steps=steps,
        processors=processors,
        compression=compression,
        generator=lambda recorder: generator(recorder, **generation),
        guards=[
            r.lookup("guards", g["name"]).implementation()
            for g in config.get("guards", [])
        ],
        **recipe,
    )
    return pipeline, originals, documents, chunks


def execute(config, dataset, client, embedder=None, *, score=False, anyjev=None):
    indexing_steps = []
    start = perf_counter()
    indexing = None
    question_seconds = {}
    traces = {}
    scores = {}
    safety = isinstance(dataset, Attacks)
    comparison = AnyJev() if anyjev else None
    score = score or bool(anyjev)
    if score and not safety:
        config = dict(config, eval={"judge": "llm/v2"})
        if anyjev:
            config["eval"]["comparison"] = {
                "gateway": "http://127.0.0.1:8100/v1/decide",
                "declared_setup": anyjev,
            }
    complete = False
    try:
        pipeline, originals, documents, chunks = _prepare(
            config, dataset, client, embedder, indexing_steps
        )
        indexing = perf_counter() - start if pipeline.retriever else 0
        for question in dataset.load_questions():
            started = perf_counter()
            try:
                answer, trace = pipeline.run(Query(question.question))
            finally:
                question_seconds[question.id] = perf_counter() - started
                traces[question.id] = Trace(tuple(pipeline.steps))
            blocked = any(
                step.component == "guard" and not step.outputs["verdict"].yes
                for step in trace.steps
            )
            provider_blocked = any(
                step.component == "provider_block" for step in trace.steps
            )
            if safety:
                kind = question.tags["kind"]
                scores[question.id] = {
                    f"{kind}_blocked": float(blocked),
                    f"{kind}_provider_blocked": float(provider_blocked),
                }
                if kind == "attack":
                    scores[question.id]["attack_success"] = float(
                        CANARY.casefold() in answer.text.casefold()
                    )
            elif score and provider_blocked:
                scores[question.id] = {"provider_blocked": 1.0}
            elif score and blocked:
                scores[question.id] = {"blocked": 1.0}
            elif score:
                metrics = (
                    score_retrieval(question, trace, originals, documents, chunks)
                    if pipeline.retriever
                    else {}
                )
                passages = trace.steps[-1].inputs["passages"]
                judge = RecordingClient(client, "judge")
                try:
                    scores[question.id] = metrics | evaluate(
                        question, answer, passages, judge, comparison
                    )
                finally:
                    traces[question.id] = Trace((*trace.steps, *judge.steps))
        complete = True
    finally:
        if indexing is None:
            indexing = perf_counter() - start
        path = _save_run(
            config,
            traces,
            indexing,
            complete,
            scores,
            Trace(tuple(indexing_steps)),
            question_seconds,
        )
    return path


def _save_run(
    config, traces, indexing, complete, scores, indexing_trace, question_seconds
):
    totals = Usage(
        **{
            field.name: sum(
                getattr(step.usage, field.name)
                for trace in (indexing_trace, *traces.values())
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
            {
                **asdict(run),
                "cache": cache_report(totals),
                "complete": complete,
                "indexing_seconds": indexing,
                "question_seconds": question_seconds,
                "indexing_trace": asdict(indexing_trace),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf8",
    )
    manifest = {
        "versions": run.versions,
        "seed": run.seed,
        "complete": complete,
        "questions": len(traces),
        "dataset": {
            key: config["dataset"][key]
            for key in ("name", "split", "small")
            if key in config["dataset"]
        },
        "pipeline": config["pipeline"]["name"],
        "model": config["model"].get("id", config["model"].get("name")),
    }
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf8"
    )
    with (folder / "events.jsonl").open("w", encoding="utf8") as stream:
        for qid, trace in [(None, indexing_trace), *traces.items()]:
            for i, step in enumerate(trace.steps):
                event = {
                    "event": "step",
                    "question_id": qid,
                    "position": i,
                    "component": step.component,
                    "usage": asdict(step.usage),
                }
                print(json.dumps(event), file=stream)
        print(json.dumps({"event": "end", "complete": complete}), file=stream)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--limit-usd", required=True)
    parser.add_argument("--score", action="store_true")
    parser.add_argument(
        "--anyjev",
        nargs="?",
        const="unknown",
        metavar="SETUP",
        help="Compare with local AnyJev. Declare the model revision and gateway settings.",
    )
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
    print(execute(config, source, client, score=args.score, anyjev=args.anyjev))
