"""Compare complete saved runs with two offline Ragas string metrics."""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import mean

from ragas.metrics.collections import ExactMatch, NonLLMStringSimilarity

from ragkit.eval.responses import compare, examples


async def benchmark(run):
    rows = examples(run)
    report = compare(rows, run["scores"])
    for name, metric in [
        ("ragas_exact_match", ExactMatch()),
        ("ragas_levenshtein", NonLLMStringSimilarity()),
    ]:
        report[name] = mean(
            [
                (await metric.ascore(reference=ref, response=answer)).value
                for _, ref, answer in rows.values()
            ]
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    for path in parser.parse_args().runs:
        run = json.loads(path.read_text(encoding="utf8"))
        print(json.dumps(asyncio.run(benchmark(run))))
