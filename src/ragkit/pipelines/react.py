import json

from ragkit.core.types import Query
from ragkit.generate.prompting import messages
from ragkit.pipelines.baseline import Baseline, RecordingClient

SEARCH = {
    "type": "function",
    "function": {
        "name": "search",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}


class ReAct(Baseline):
    def __init__(self, client, *args, max_steps, **kwargs):
        super().__init__(client, *args, **kwargs)
        self.planner = RecordingClient(client, "react")
        self.max_steps = max_steps

    def retrieve(self, query, steps):
        hits = {hit.chunk.id: hit for hit in super().retrieve(query, steps)}
        searches = [query.text]
        for _ in range(self.max_steps):
            prompt = messages("react", query, hits.values(), searches=searches)
            reply = self.planner.complete(prompt, [SEARCH], None)
            steps.extend(self.planner.steps)
            self.planner.steps.clear()
            if not reply.tool_calls:
                break
            function = reply.tool_calls[0].get("function")
            if not isinstance(function, dict) or function.get("name") != "search":
                break
            try:
                args = json.loads(function.get("arguments", ""))
            except (ValueError, TypeError):
                break
            text = args.get("query") if isinstance(args, dict) else None
            if (
                not isinstance(text, str)
                or not text.strip()
                or text.strip() in searches
            ):
                break
            searches.append(text.strip())
            for hit in super().retrieve(Query(text.strip()), steps):
                hits.setdefault(hit.chunk.id, hit)
        return list(hits.values())
