import json
from collections.abc import Mapping

from ragkit.core.types import Query, Step, Usage
from ragkit.generate.prompting import messages
from ragkit.judge.llm import JudgeFiltered
from ragkit.pipelines.adaptive import Limited
from ragkit.pipelines.react import SEARCH


class Plan(Limited):
    def retrieve(self, query, steps):
        plan = self.ask("plan", query, [], limit=self.max_steps)
        searches = dict.fromkeys(
            line.strip() for line in plan.splitlines() if line.strip()
        )
        hits = {}
        for text in (list(searches) or [query.text])[: self.max_steps]:
            for hit in super().retrieve(Query(text), steps):
                hits.setdefault(hit.chunk.id, hit)
        return list(hits.values())


class Agent(Limited):
    def __init__(self, *args, keyword=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.keyword = keyword

    def retrieve(self, query, steps):
        tools = {"search": self.retriever}
        if self.keyword:
            tools = {"keyword": self.keyword, "semantic": self.retriever, "chunk": None}
        specs = [
            {"type": "function", "function": dict(SEARCH["function"], name=name)}
            for name in tools
        ]
        seen = []
        hits = {}
        previews = {}
        opened = set()
        for _ in range(self.max_steps):
            evidence = {
                key: hit.chunk.text
                if not self.keyword or key in opened
                else previews[key]
                for key, hit in hits.items()
            }
            reply = self.recorder.complete(
                messages("agent", query, [], history=seen, evidence=evidence),
                specs,
                None,
            )
            if reply.finish_reason == "content_filter":
                raise JudgeFiltered("Filtered tool selection")
            if not reply.tool_calls or not isinstance(
                call := reply.tool_calls[0], Mapping
            ):
                break
            fn = call.get("function")
            if (
                not isinstance(fn, Mapping)
                or not isinstance(name := fn.get("name"), str)
                or name not in tools
            ):
                break
            try:
                args = json.loads(fn.get("arguments", ""))
            except (TypeError, ValueError):
                break
            text = args.get("query") if isinstance(args, dict) else None
            if (
                not isinstance(text, str)
                or not (text := text.strip())
                or (name, text) in seen
            ):
                break
            seen.append((name, text))
            if name == "chunk":
                if text not in hits:
                    break
                opened.add(text)
                steps.append(
                    Step("chunk", {"id": text}, {"chunk": hits[text].chunk}, Usage())
                )
            else:
                search = Query(text)
                ranked = self.search(search, steps, tools[name])
                visible = (
                    self.compression.process(search, ranked)
                    if self.compression
                    else ranked
                )
                if self.keyword:
                    for hit in visible:
                        previews.setdefault(hit.chunk.id, hit.chunk.text[:160])
                for hit in ranked if self.keyword else visible:
                    hits.setdefault(hit.chunk.id, hit)
        if not hits and not any(s.component == "retrieve" for s in steps):
            steps.append(
                Step("retrieve", {"query": query, "k": self.k}, {"ranked": []}, Usage())
            )
        return (
            [hits[key] for key in hits if key in opened]
            if self.keyword
            else list(hits.values())
        )
