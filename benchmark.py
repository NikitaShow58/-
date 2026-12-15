import argparse
import csv
import time
from pathlib import Path

import torch
import yaml

from baseline import BaselineMatcher
from two_stage import TwoStageMatcher
from utils import load_jsonl, sync


def timed(fn, device):
    sync(device)
    start = time.perf_counter()
    result = fn()
    sync(device)
    return result, (time.perf_counter() - start) * 1000.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out", default="results/benchmark.csv")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = cfg["device"]
    resumes = load_jsonl("data/sample_resumes.jsonl")[: cfg["max_queries"]]
    vacancies = load_jsonl("data/sample_vacancies.jsonl")
    vacancy_texts = [v["text"] for v in vacancies]

    baseline = BaselineMatcher(
        cfg["cross_encoder"],
        device=device,
        batch_size=cfg["batch_size"],
    )
    two_stage = TwoStageMatcher(
        cfg["bi_encoder"],
        cfg["cross_encoder"],
        device=device,
        use_faiss_gpu=cfg["use_faiss_gpu"],
        batch_size=cfg["batch_size"],
    )

    # Прогрев
    baseline.rank(resumes[0]["text"], vacancy_texts[:2], top_k=1)
    two_stage.build_index(vacancy_texts)
    two_stage.rank(resumes[0]["text"], top_k=cfg["top_k"])

    rows = []
    for resume in resumes:
        _, baseline_ms = timed(
            lambda: baseline.rank(resume["text"], vacancy_texts),
            device,
        )
        _, two_stage_ms = timed(
            lambda: two_stage.rank(resume["text"], top_k=cfg["top_k"]),
            device,
        )
        rows.append({
            "resume_id": resume["id"],
            "baseline_ms": round(baseline_ms, 3),
            "two_stage_ms": round(two_stage_ms, 3),
            "speedup": round(baseline_ms / two_stage_ms, 2),
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
