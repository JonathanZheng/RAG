"""Compare completed runs on the same questions without contacting a model."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np


def _paired_rows(first, run, metrics):
    rows = [["Question", "Metric", "Difference"], ["---", "---", "---:"]]
    for metric in metrics:
        differences = []
        for qid, baseline in sorted(first["scores"].items()):
            scores = run["scores"][qid]
            if metric in baseline and metric in scores:
                delta = scores[metric] - baseline[metric]
                differences.append(delta)
                rows.append([qid, metric, f"{delta:+.4f}"])
        if differences:
            rng = np.random.default_rng(0)
            samples = rng.choice(differences, size=(2000, len(differences)))
            low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
            rows.append(
                [
                    "Mean (95% bootstrap CI)",
                    metric,
                    f"{mean(differences):+.4f} [{low:+.4f}, {high:+.4f}]",
                ]
            )
        else:
            rows.append(["No pairs", metric, "n/a"])
    return rows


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
        for label, percentile in (("median", 50), ("p95", 95)):
            rows.append(
                [
                    f"{label} pipeline seconds",
                    *[
                        f"{np.percentile(list(r['question_seconds'].values()), percentile):.6f}"
                        for r in runs
                    ],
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
    sections = [_table(rows)]
    if metrics:
        for column, run in zip(columns[1:], runs[1:]):
            sections.append(f"### {column} minus {columns[0]}")
            sections.append(_table(_paired_rows(first, run, metrics)))
    return "\n\n".join(sections)


def _table(rows):
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    print(compare(parser.parse_args().paths))
