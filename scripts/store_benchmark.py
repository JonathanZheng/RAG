"""Local synthetic search only. No model, downloads or API calls."""

from statistics import mean
from time import perf_counter

import faiss
import numpy as np

from ragkit.core.types import Chunk, Query, Span
from ragkit.index.chroma import ChromaIndex
from ragkit.index.local import VectorIndex

faiss.omp_set_num_threads(1)
rng = np.random.default_rng(32)
vectors = rng.standard_normal((4200, 64), dtype=np.float32)
faiss.normalize_L2(vectors)


class Lookup:
    def embed(self, texts, kind):
        return [vectors[int(text)] for text in texts]


chunks = [Chunk(str(i), Span(str(i), 0, 1), "", (str(i),)) for i in range(4000)]
queries = [Query(str(i)) for i in range(4000, 4200)]
flat = VectorIndex(Lookup())
chroma = ChromaIndex(Lookup())
for store in (flat, chroma):
    store.build(chunks)
ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(64), 64, 64, faiss.METRIC_INNER_PRODUCT)
ivf.train(vectors[:4000])
ivf.add(vectors[:4000])
ivf.nprobe = 8


def measure(name, search, reference=None):
    search(queries[0])
    start = perf_counter()
    results = [set(search(q)) for q in queries]
    ms = (perf_counter() - start) * 1000 / len(queries)
    recall = mean(len(a & b) / 5 for a, b in zip(results, reference or results))
    print(f"{name}: {ms:.3f} ms/query, recall@5 {recall:.3f}")
    return results


def ids(store, q):
    return [int(h.chunk.id) for h in store.search(q, 5)]


truth = measure("memory", lambda q: ids(flat, q))
measure("Chroma HNSW", lambda q: ids(chroma, q), truth)
measure(
    "FAISS IVF", lambda q: ivf.search(vectors[int(q.text)][None, :], 5)[1][0], truth
)
