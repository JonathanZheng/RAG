"""Run with uv run --with pyarrow==22.0.0 python3 scripts/download.py."""

import json
from pathlib import Path
from urllib.request import urlopen

import pyarrow as pa
from pyarrow import parquet

from ragkit.eval.datasets import SOURCES, verify


def download(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    for name, source in SOURCES.items():
        path = root / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(source["url"], timeout=90) as response:
                data = response.read(64 * 1024 * 1024)
        verify(data, source["sha256"], name)
        if name == "hotpot.parquet":
            table = parquet.ParquetFile(pa.BufferReader(data))
            rows = next(table.iter_batches(batch_size=400)).to_pylist()
        if not path.exists():
            path.write_bytes(data)
    (root / "hotpot.json").write_bytes(json.dumps(rows, sort_keys=True).encode())


if __name__ == "__main__":
    download(Path("downloads"))
