"""Score saved judge inputs and calibrate completeness offline."""

import argparse
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean

from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.translate.meteor_score import meteor_score
from rapidfuzz.distance import LCSseq, Levenshtein


class NoSynonyms:
    @staticmethod
    def synsets(word):
        return ()


def overlap(answer, reference):
    hyp, ref = answer.lower().split(), reference.lower().split()
    if not hyp or not ref:
        return {"bleu": 0.0, "rouge_l": 0.0, "meteor": 0.0}
    n = min(4, len(hyp))
    return {
        "bleu": sentence_bleu(
            [ref],
            hyp,
            weights=(1 / n,) * n,
            smoothing_function=SmoothingFunction().method1,
        ),
        "rouge_l": 2 * LCSseq.similarity(ref, hyp) / (len(ref) + len(hyp)),
        "meteor": meteor_score([ref], hyp, wordnet=NoSynonyms()),
    }


def examples(run):
    if not run["complete"]:
        raise ValueError("Expected a complete run")
    rows = {}
    for key, scores in run["scores"].items():
        if "completeness" not in scores:
            continue
        for step in run["traces"][key]["steps"]:
            if step["component"] == "judge":
                data = json.loads(step["inputs"]["messages"][-1]["content"])
                if "reference" in data:
                    rows[key] = (data["question"], data["reference"], data["answer"])
                    break
        if key not in rows:
            raise ValueError("Missing reference judge input")
    if not rows:
        raise ValueError("No judged answers")
    return rows


def compare(rows, scores):
    values = [
        {
            **overlap(answer, ref),
            "exact_match": scores[key]["exact_match"],
            "completeness": scores[key]["completeness"],
            "rapidfuzz_levenshtein": Levenshtein.normalized_similarity(answer, ref),
        }
        for key, (_, ref, answer) in rows.items()
    ]
    return {
        "answers": len(values),
        **{k: mean(v[k] for v in values) for k in values[0]},
    }


def cells(key, row):
    # Prefix potential spreadsheet formulas in untrusted fields.
    return [
        "'" + s if s.lstrip().startswith(("=", "+", "-", "@")) else s
        for s in ("id-" + key, *row)
    ]


def export(rows, path):
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "question", "reference", "answer", "complete"])
        for key in Random(0).sample(sorted(rows), min(25, len(rows))):
            writer.writerow([*cells(key, rows[key]), ""])


def agreement(rows, scores, path):
    seen = set()
    matches = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["id", "question", "reference", "answer", "complete"]:
            raise ValueError("Unexpected rating columns")
        for identity, question, ref, answer, rating in reader:
            key = identity.removeprefix("id-")
            if (
                key in seen
                or key not in rows
                or cells(key, rows[key]) != [identity, question, ref, answer]
            ):
                raise ValueError("Duplicate or mismatched example")
            seen.add(key)
            if rating == "":
                continue
            if rating not in ("0", "1"):
                raise ValueError("Expected 0 or 1")
            matches.append((rating == "1") == (scores[key]["completeness"] == 1))
    if not matches:
        raise ValueError("No ratings")
    return {"rated": len(matches), "agreement": mean(matches)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export", type=Path)
    group.add_argument("--ratings", type=Path)
    args = parser.parse_args()
    run = json.loads(args.run.read_text(encoding="utf8"))
    rows = examples(run)
    if args.export:
        export(rows, args.export)
    elif args.ratings:
        print(json.dumps(agreement(rows, run["scores"], args.ratings)))
    else:
        print(json.dumps(compare(rows, run["scores"])))
