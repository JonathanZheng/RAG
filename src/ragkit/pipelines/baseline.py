from time import perf_counter

from ragkit.core.interfaces import ModelClient, Retriever
from ragkit.core.models import SchemaRetryError
from ragkit.core.types import Answer, Query, Step, Trace, Usage
from ragkit.generate.prompting import ZeroShot


class RecordingClient:
    """One recorder per component, sharing the run's underlying client."""

    def __init__(self, client: ModelClient, component: str):
        self.client = client
        self.component = component
        self.steps = []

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
        transform_client=None,
        generator=ZeroShot,
    ):
        self.recorder = RecordingClient(client, "generate")
        self.generator = generator(self.recorder)
        self.retriever = retriever
        self.k = k
        self.transform_client = transform_client

    def retrieve(self, query, steps):
        ranked = []
        if self.retriever is not None:
            start = perf_counter()
            ranked = self.retriever.retrieve(query, self.k)
            if self.transform_client:
                steps.extend(self.transform_client.steps)
                self.transform_client.steps.clear()
            steps.append(
                Step(
                    "retrieve",
                    {"query": query, "k": self.k},
                    {"ranked": ranked},
                    Usage(seconds=perf_counter() - start),
                )
            )
        return ranked

    def run(self, query: Query) -> tuple[Answer, Trace]:
        steps = []
        ranked = self.retrieve(query, steps)
        self.recorder.steps.clear()
        answer = self.generator.generate(query, ranked)
        steps.extend(self.recorder.steps)
        steps.append(
            Step(
                "answer",
                {"query": query, "passages": [hit.chunk.text for hit in ranked]},
                {"answer": answer},
                Usage(),
            )
        )
        return answer, Trace(tuple(steps))
