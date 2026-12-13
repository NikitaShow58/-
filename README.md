# scripts/benchmark_baseline.py
import time, random, json, numpy as np
from sentence_transformers import CrossEncoder

def measure_baseline(resume, jobs, ce, n_pairs=2000, repeats=3):
    sample = random.sample(jobs, n_pairs)
    pairs = [[resume, jd] for jd in sample]
    # warm-up
    ce.predict(pairs[:32], batch_size=32)
    latencies = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        ce.predict(pairs, batch_size=64)
        latencies.append(time.perf_counter() - t0)
    per_pair = np.mean(latencies) / n_pairs
    return {
        "per_pair_ms": per_pair * 1000,
        "extrapolated_50k_ms": per_pair * 50_000 * 1000,
        "std_ms": np.std(latencies) * 1000,
    }
