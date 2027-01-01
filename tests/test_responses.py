import csv
import json

import pytest

from ragkit.eval.responses import agreement, compare, examples, export, overlap


def test_overlap():
    assert overlap("Red fox", "red fox") == pytest.approx(
        {"bleu": 1, "rouge_l": 1, "meteor": 0.9375}
    )
    assert overlap("red", "red")["bleu"] == 1
    assert overlap("fox red", "red fox")["rouge_l"] == 0.5
    for answer in ("", "wolf"):
        assert not any(overlap(answer, "red fox").values())


def test_saved_run():
    data = {"question": "Colour?", "reference": "red", "answer": "red"}
    step = {
        "component": "judge",
        "inputs": {"messages": [{"content": json.dumps(data)}]},
    }
    scores = {"q": {"completeness": 1, "exact_match": 1}, "blocked": {"blocked": 1}}
    run = {"complete": True, "scores": scores, "traces": {"q": {"steps": [step]}}}
    result = compare(examples(run), scores)
    assert result["answers"] == result["rapidfuzz_levenshtein"] == 1
    run["complete"] = False
    with pytest.raises(ValueError):
        examples(run)


def test_sheet(tmp_path):
    path = tmp_path / "ratings.csv"
    rows = {str(i): ("Q,\n?", "red", " =1+2") for i in range(30)}
    scores = {key: {"completeness": 0.8} for key in rows}
    export(rows, path)
    with path.open(newline="") as stream:
        sheet = list(csv.reader(stream))
    assert len(sheet) == 26
    assert sheet[1][3:] == ["' =1+2", ""]

    def read():
        with path.open("w", newline="") as stream:
            csv.writer(stream).writerows(sheet)
        return agreement(rows, scores, path)

    with pytest.raises(ValueError, match="No ratings"):
        read()
    sheet[1][-1], sheet[2][-1] = "0", "1"
    assert read() == {"rated": 2, "agreement": 0.5}
    sheet[2][-1] = "2"
    with pytest.raises(ValueError, match="0 or 1"):
        read()
    sheet[2] = sheet[1].copy()
    with pytest.raises(ValueError, match="Duplicate"):
        read()
    sheet.pop(2)
    sheet[1][3] = "edited"
    with pytest.raises(ValueError, match="mismatched"):
        read()


def test_ragas_comparison(monkeypatch):
    import asyncio

    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "true")
    pytest.importorskip("ragas")
    from ragkit.eval.compare_ragas import benchmark

    data = {"question": "Colour?", "reference": "red", "answer": "Red!"}
    step = {
        "component": "judge",
        "inputs": {"messages": [{"content": json.dumps(data)}]},
    }
    run = {
        "complete": True,
        "scores": {"q": {"completeness": 1, "exact_match": 1}},
        "traces": {"q": {"steps": [step]}},
    }
    report = asyncio.run(benchmark(run))
    assert report["exact_match"] == 1
    assert report["ragas_exact_match"] == 0
    assert report["ragas_levenshtein"] == report["rapidfuzz_levenshtein"] == 0.5
