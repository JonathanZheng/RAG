import json
import re

from ragkit.core.types import Answer
from ragkit.generate.prompting import ZeroShot, messages
from ragkit.judge.llm import LLMJudge


class Grounded(ZeroShot):
    def generate(self, query, results):
        abstain = Answer("I don't know.", confidence=0.0)
        sources = {hit.chunk.id: hit.chunk.text for hit in results}
        if not sources:
            return abstain
        schema = {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "citations": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["answer", "citations"],
            "additionalProperties": False,
        }
        reply = self.client.complete(
            messages(
                "grounded",
                query,
                [],
                sources=sources,
                context_format=self.context_format,
            ),
            [],
            schema,
        )
        if reply.tool_calls or reply.finish_reason not in (None, "stop"):
            return abstain
        data = json.loads(reply.text)
        text = data["answer"].strip()
        ids = tuple(dict.fromkeys(data["citations"]))
        if not text or not ids or not set(ids) <= sources.keys():
            return abstain
        # References belong exclusively in cited_chunk_ids.
        if re.search(
            r"[\[\]【】⁰¹²³⁴⁵⁶⁷⁸⁹]|\(\s*(?:source|ref|citation)\b|<cite\b",
            text,
            re.IGNORECASE,
        ):
            return abstain
        judge = LLMJudge(self.client)
        verdict = judge.judge(
            "groundedness",
            {
                "question": query.text,
                "answer": text,
                "passages": [sources[i] for i in ids],
            },
        )
        if not verdict.yes:
            return Answer(abstain.text, confidence=verdict.score)
        for chunk_id in ids:
            support = judge.judge(
                "citation", {"answer": text, "passage": sources[chunk_id]}
            )
            if not support.yes:
                return Answer(abstain.text, confidence=verdict.score)
        return Answer(text, ids, verdict.score)
