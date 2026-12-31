from dataclasses import replace
from time import perf_counter

from ragkit.core.interfaces import ModelClient, Retriever
from ragkit.core.models import SchemaRetryError
from ragkit.core.types import Answer, Query, Step, Trace, Usage
from ragkit.generate.prompting import ZeroShot
from ragkit.judge.llm import JudgeFiltered


class RecordingClient:
    """One recorder per component, sharing the run's underlying client."""

    def __init__(self, client: ModelClient, component: str, steps=None):
        self.client = client
        self.component = component
        self.steps = [] if steps is None else steps

    def complete(self, messages, tools, schema, *, logprobs=False, prefix=None):
        try:
            reply = self.client.complete(
                messages, tools, schema, logprobs=logprobs, prefix=prefix
            )
        except SchemaRetryError as error:
            self.steps.append(
                Step(
                    self.component,
                    {"messages": messages},
                    {"failed": True},
                    error.usage,
                )
            )
            raise
        self.steps.append(
            Step(self.component, {"messages": messages}, {"reply": reply}, reply.usage)
        )
        return reply


class Baseline:
    def __init__(
        self,
        client: ModelClient,
        retriever: Retriever | None = None,
        k=0,
        steps=None,
        processors=(),
        compression=None,
        generator=ZeroShot,
        guards=(),
    ):
        self.steps = [] if steps is None else steps
        self.recorder = RecordingClient(client, "generate", self.steps)
        self.guards = guards
        self.generator = generator(self.recorder)
        self.retriever = retriever
        self.k = k
        self.processors = processors
        self.compression = compression

    def search(self, query, steps, retriever=None):
        ranked = []
        if self.retriever is not None:
            start = perf_counter()
            ranked = (retriever or self.retriever).retrieve(query, self.k)
            for processor in self.processors:
                ranked = processor.process(query, ranked)
            steps.append(
                Step(
                    "retrieve",
                    {"query": query, "k": self.k},
                    {"ranked": ranked},
                    Usage(seconds=perf_counter() - start),
                )
            )
        return ranked

    def retrieve(self, query, steps):
        ranked = self.search(query, steps)
        return self.compression.process(query, ranked) if self.compression else ranked

    def allowed(self, text, stage):
        for guard in self.guards:
            verdict = guard.check(text, stage)
            self.steps.append(
                Step(
                    "guard",
                    {"stage": stage, "name": type(guard).__name__},
                    {"verdict": verdict},
                    Usage(),
                )
            )
            if not verdict.yes:
                return False
        return True

    def run(self, query: Query) -> tuple[Answer, Trace]:
        steps = self.steps
        steps.clear()
        if not self.allowed(query.text, "input"):
            return Answer("Blocked"), Trace(tuple(steps))
        ranked = []
        try:
            ranked = self.retrieve(query, steps)
            answer = self.generator.generate(query, ranked)
        except JudgeFiltered:
            # The recorder captured the filtered model call and its usage.
            answer = Answer("Blocked")
        provider_blocks = sum(
            "reply" in step.outputs
            and step.outputs["reply"].finish_reason == "content_filter"
            for step in steps
        )
        if provider_blocks:
            steps.append(
                Step("provider_block", {}, {"count": provider_blocks}, Usage())
            )
        if provider_blocks or not self.allowed(answer.text, "output"):
            answer = Answer("Blocked")
            # Follow-up searches and transforms can copy generated drafts.
            # Preserve the initial retrieval for metrics and all step usage.
            ranked = []
            after_search = False
            for i, step in enumerate(steps):
                if "reply" in step.outputs or (
                    after_search and step.component not in {"guard", "provider_block"}
                ):
                    steps[i] = replace(step, inputs={}, outputs={"blocked": True})
                if step.component == "retrieve":
                    if step.inputs.get("query") != query and not after_search:
                        steps[i] = replace(step, inputs={"k": self.k})
                    after_search = True
        steps.append(
            Step(
                "answer",
                {"query": query, "passages": [hit.chunk.text for hit in ranked]},
                {"answer": answer},
                Usage(),
            )
        )
        return answer, Trace(tuple(steps))
