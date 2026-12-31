import json

from ragkit.core.types import Query, Step, Usage
from ragkit.generate.prompting import messages
from ragkit.judge.llm import JudgeFiltered
from ragkit.pipelines.baseline import Baseline

CORRECTION = {
    "type": "object",
    "required": ["keep", "search"],
    "properties": {
        "keep": {"type": "array", "items": {"type": "integer", "minimum": 0}},
        "search": {"type": "string"},
    },
}


class Limited(Baseline):
    def __init__(self, *args, max_steps, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_steps = max_steps

    def ask(self, prompt, query, hits, *, schema=None, **extra):
        # Drafts and reflection prompts share generation redaction and accounting.
        reply = self.recorder.complete(
            messages(prompt, query, hits, **extra), [], schema
        )
        if reply.finish_reason == "content_filter":
            raise JudgeFiltered("Provider filtered planning response")
        if reply.finish_reason != "stop" or reply.tool_calls:
            return ""
        return reply.text.strip()


class Adaptive(Limited):
    route = None

    def retrieve(self, query, steps):
        route = self.route
        if route is None:
            route = self.ask("route", query, []).lower()
            if route not in {"direct", "single", "self_rag"}:
                route = "single"
        if route == "direct":
            # Preserve first-search metrics with zero hits for skipped searches.
            steps.append(
                Step(
                    "retrieve",
                    {"query": query, "k": self.k, "skipped": True},
                    {"ranked": []},
                    Usage(),
                )
            )
            return []

        hits = super().retrieve(query, steps)
        searches = [query.text.strip()]
        draft = ""
        for turn in range(self.max_steps):
            if route == "corrective":
                raw = self.ask(
                    "correct", query, hits, searches=searches, schema=CORRECTION
                )
                try:
                    decision = json.loads(raw)
                except ValueError:
                    return []
                if not isinstance(decision, dict) or not isinstance(
                    decision.get("keep"), list
                ):
                    return []
                keep = {i for i in decision["keep"] if type(i) is int}
                hits = [hit for i, hit in enumerate(hits) if i in keep]
                text = decision.get("search")
                # Grade even the last batch before exposing it to the generator.
                if turn + 1 == self.max_steps:
                    break
            elif route == "self_rag":
                draft = self.ask("draft", query, hits)
                if not draft:
                    break
                text = self.ask("reflect", query, hits, draft=draft, searches=searches)
                if text == "DONE":
                    break
            elif route == "flare":
                draft = self.ask("flare", query, hits, draft=draft, searches=searches)
                draft, marker, text = draft.partition("[SEARCH]")
                if not marker:
                    break
            else:
                break
            if (
                not isinstance(text, str)
                or not (text := text.strip())
                or text in searches
            ):
                break
            searches.append(text)
            combined = {hit.chunk.id: hit for hit in hits}
            for hit in super().retrieve(Query(text), steps):
                combined.setdefault(hit.chunk.id, hit)
            hits = list(combined.values())
        return hits


class Corrective(Adaptive):
    route = "corrective"


class SelfRAG(Adaptive):
    route = "self_rag"


class Flare(Adaptive):
    route = "flare"
