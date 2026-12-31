"""Compare completed runs on the same questions without contacting a model."""

import argparse
import json
from pathlib import Path
from statistics import mean


def compare(paths):
    if not paths:
        raise ValueError("Expected at least one run")
    runs = [json.loads(p.read_text(encoding="utf8")) for p in paths]
    first = runs[0]
    for run in runs:
        if (
            not run["complete"]
            or not run["traces"]
            or (run["scores"] and run["scores"].keys() != run["traces"].keys())
        ):
            raise ValueError("Expected complete runs")
        if (
            run["traces"].keys() != first["traces"].keys()
            or run["scores"].keys() != first["scores"].keys()
            or any(
                run["config"].get(key) != first["config"].get(key)
                for key in ("dataset", "eval", "model")
            )
        ):
            raise ValueError("Expected matching questions, dataset and judge settings")
    columns = []
    for path, run in zip(paths, runs):
        name = run["config"]["pipeline"]["name"]
        if name == "self_rag":
            name = "Self RAG (prompted)"
        columns.append(f"{name} ({path.parent.name})")
    rows = [["Metric", *columns], ["---", *(["---:"] * len(paths))]]
    rows.append(["questions", *[str(len(r["traces"])) for r in runs]])
    rows.append(
        [
            "k",
            *[
                str(
                    r["config"].get("retrieve", {}).get("retriever", {}).get("k", "n/a")
                )
                for r in runs
            ],
        ]
    )
    metrics = sorted(
        {name for r in runs for scores in r["scores"].values() for name in scores}
    )
    for metric in metrics:
        row = [metric]
        for run in runs:
            values = [s[metric] for s in run["scores"].values() if metric in s]
            row.append(f"{mean(values):.4f}" if values else "n/a")
        rows.append(row)
    if all("question_seconds" in run for run in runs):
        rows.append(
            [
                "mean pipeline seconds",
                *[f"{mean(r['question_seconds'].values()):.6f}" for r in runs],
            ]
        )
        for field in (
            "cost",
            "billed_cost",
            "input_tokens",
            "output_tokens",
            "cached_tokens",
        ):
            indexing = [
                sum(s["usage"][field] for s in r["indexing_trace"]["steps"])
                for r in runs
            ]
            rows.append([f"indexing {field}", *[f"{v:.8g}" for v in indexing]])
            rows.append(
                [
                    f"mean question {field}",
                    *[
                        f"{(r['totals'][field] - v) / len(r['traces']):.8g}"
                        for r, v in zip(runs, indexing)
                    ],
                ]
            )
    for field in first["totals"]:
        rows.append([field, *[f"{r['totals'][field]:.8g}" for r in runs]])
    for field in ("cache_hit_share", "cache_saving_usd"):
        rows.append(
            [
                field,
                *[f"{r['cache'][field]:.8g}" if "cache" in r else "n/a" for r in runs],
            ]
        )
    rows.append(["indexing_seconds", *[f"{r['indexing_seconds']:.3f}" for r in runs]])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    print(compare(parser.parse_args().paths))
