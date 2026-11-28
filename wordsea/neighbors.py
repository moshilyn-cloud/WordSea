"""Encode full records and retain every pair above a cosine cutoff."""

import math
from pathlib import Path
from time import perf_counter


def exact_neighbors(vectors, cutoff):
    """Compare each pair of unit vectors once and retain the qualifying pairs."""
    ids = sorted(vectors)
    if not -1 <= cutoff <= 1:
        raise ValueError("余弦阈值需要在 -1 至 1 之间")
    rows = {record_id: [] for record_id in ids}
    for first, source in enumerate(ids):
        for second in range(first + 1, len(ids)):
            target = ids[second]
            score = max(-1.0, min(1.0, sum(a * b for a, b in zip(vectors[source], vectors[target])) if not hasattr(math, 'sumprod') else math.sumprod(vectors[source], vectors[target])))
            if score > cutoff:
                rows[source].append((target, score))
                rows[target].append((source, score))
    return {
        source: tuple(sorted(row, key=lambda item: (-item[1], item[0])))
        for source, row in rows.items()
    }


def encode_neighbors(records, model_path, cutoff, threads):
    import numpy
    import torch
    import transformers

    from .local_encoder import LocalEncoder

    started = perf_counter()
    model_path = Path(model_path).resolve(strict=True)
    encoder = LocalEncoder({"model_path": model_path, "threads": threads, "max_tokens": 512})
    vectors = {}
    chunk_counts = []
    encoder.open_batch()
    for record_id, record in records.items():
        chunks = encoder.document_vectors_batch(record["记忆内容"])
        if not chunks or any(chunk.shape != (768,) or chunk.dtype != numpy.float32
                             or not numpy.isfinite(chunk).all() for chunk in chunks):
            raise ValueError(f"{record_id} 需要有限的 768 维 float32 向量")
        chunk_counts.append(len(chunks))
        if len(chunks) == 1:
            encoded_vector = chunks[0]
        else:
            pooled = numpy.mean(chunks, axis=0)
            norm = numpy.linalg.norm(pooled)
            if norm == 0:
                raise ValueError(f"{record_id} 的分块平均向量为零")
            encoded_vector = pooled / norm
        vector = tuple(map(float, encoded_vector))
        norm = math.sqrt(sum(x * x for x in vector))
        if not math.isclose(norm, 1.0, rel_tol=0, abs_tol=1e-5):
            raise ValueError(f"{record_id} 的编码向量长度异常：{norm}")
        vectors[record_id] = vector
    encoded = perf_counter()
    result = exact_neighbors(vectors, cutoff)
    return result, {
        "model_path": str(model_path), "model_fingerprint": encoder.fingerprint,
        "max_tokens": encoder.max_tokens, "threads": encoder.threads, "vector_dimension": 768,
        "min_chunks_per_record": min(chunk_counts, default=0),
        "max_chunks_per_record": max(chunk_counts, default=0),
        "encoded_records": len(vectors), "cosine_cutoff": cutoff,
        "numpy": numpy.__version__, "torch": torch.__version__, "transformers": transformers.__version__,
        "encoder_seconds": encoded - started, "neighbors_seconds": perf_counter() - encoded,
    }
