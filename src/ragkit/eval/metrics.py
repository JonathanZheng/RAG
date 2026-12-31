import re
import string
from collections import Counter
from math import log2

from ragkit.core.interfaces import Judge
from ragkit.judge.llm import LLMJudge


def tokens(text):
    plain = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", plain).split()


def evaluate(question, answer, passages, client, comparison: Judge | None = None):
    predicted, gold = tokens(answer.text), tokens(question.gold_answer)
    scores = {"exact_match": float(predicted == gold)}
    criteria = ["completeness"]
    if question.tags["dataset"] == "hotpotqa":
        common = sum((Counter(predicted) & Counter(gold)).values())
        if predicted != gold and any(
            t in (["yes"], ["no"], ["noanswer"]) for t in (predicted, gold)
        ):
            common = 0
        scores["correctness"] = (
            2 * common / (len(predicted) + len(gold)) if predicted or gold else 1.0
        )
    else:
        criteria.append("correctness")
    inputs = {
        "question": question.question,
        "answer": answer.text,
        "reference": question.gold_answer,
        "passages": [],
    }
    judge = LLMJudge(client)
    verdicts = judge.evaluate(criteria, inputs)
    if passages:
        evidence = {
            "question": question.question,
            "answer": answer.text,
            "passages": passages,
        }
        verdicts.update(judge.evaluate(["groundedness", "utilisation"], evidence))
        if comparison:
            verdicts["relevance"] = judge.judge("relevance", evidence)
    if comparison:
        for key, verdict in verdicts.items():
            other = comparison.judge(key, inputs if key in criteria else evidence)
            scores[f"anyjev_{key}"] = other.score
            scores[f"agreement_{key}"] = float(other.yes == verdict.yes)
    return scores | {key: v.score for key, v in verdicts.items()}


def retrieval(question, trace, originals, documents, indexed_chunks):
    """Count surviving original characters once, even across overlapping windows."""
    step = next(s for s in trace.steps if s.component == "retrieve")
    k = step.inputs["k"]
    ranked = step.outputs["ranked"][:k]
    spans = question.gold_spans
    ids = {s.document_id for s in spans}
    gold = [
        {
            (s.document_id, i)
            for i in range(s.start, s.end)
            if not originals[s.document_id].text[i].isspace()
        }
        for s in spans
    ]
    gold = [g for g in gold if g]
    if not gold:
        return {}
    target = set.union(*gold)
    surviving = {
        (key, i) for key in ids for i in documents[key].offsets if i is not None
    }

    def coverage(chunk):
        span = chunk.span
        return {
            p
            for p in target
            if p[0] == span.document_id
            and span.start <= p[1] < span.end
            and p in surviving
        }

    def found(chars):
        return sum(2 * len(g & chars) >= len(g) for g in gold)

    covered = set()
    dcg = rr = 0.0
    for rank, hit in enumerate(ranked, 1):
        before = found(covered)
        covered.update(coverage(hit.chunk))
        gain = found(covered) - before
        if gain and not rr:
            rr = 1 / rank
        dcg += gain / log2(rank + 1)
    choices = [coverage(c) for c in indexed_chunks if c.span.document_id in ids]
    # Give every unreachable span its own ideal hit. Break ties between
    # indexed chunks by additional coverage of the still missing spans.
    unreachable = len(gold) - found(set().union(*choices))
    ideal = set()
    idcg = 0.0
    for rank in range(1, k + 1):
        missing = [g for g in gold if 2 * len(g & ideal) < len(g)]
        remaining = set().union(*missing) - ideal
        best = max(
            choices, key=lambda c: (found(ideal | c), len(c & remaining)), default=set()
        )
        gain = found(ideal | best) - found(ideal)
        if not gain and unreachable:
            unreachable -= 1
            gain = 1
        elif best & remaining:
            ideal.update(best)
        else:
            break
        idcg += gain / log2(rank + 1)
    return {
        "recall": len(covered) / len(target),
        "mrr": rr,
        "ndcg": min(1.0, dcg / idcg) if idcg else 0.0,
        "all_found": float(found(covered) == len(gold)),
    }
