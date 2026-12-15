import argparse
import json
import random
from pathlib import Path

SKILLS = [
    "python", "sql", "pytorch", "machine learning", "nlp", "docker",
    "kubernetes", "airflow", "spark", "java", "c++", "linux", "git",
    "data analysis", "statistics", "recommender systems", "faiss",
]

TITLES = [
    "Data Scientist", "ML Engineer", "NLP Engineer",
    "Recommendation Systems Engineer", "Backend Developer",
    "Data Analyst", "MLOps Engineer",
]


def make_resume(i):
    skills = random.sample(SKILLS, k=random.randint(3, 7))
    years = random.randint(0, 15)
    return {
        "id": f"r{i}",
        "text": (
            f"Resume {i}. Skills: {', '.join(skills)}. "
            f"Experience: {years} years. Education: technical university."
        ),
    }


def make_vacancy(i):
    skills = random.sample(SKILLS, k=random.randint(3, 8))
    title = random.choice(TITLES)
    return {
        "id": f"v{i}",
        "text": (
            f"Vacancy {i}. Title: {title}. "
            f"Required skills: {', '.join(skills)}. "
            f"Description: develop and maintain production ML systems."
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resumes", type=int, default=20)
    parser.add_argument("--vacancies", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()

    random.seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "sample_resumes.jsonl", "w", encoding="utf-8") as f:
        for i in range(args.resumes):
            f.write(json.dumps(make_resume(i), ensure_ascii=False) + "\n")

    with open(out / "sample_vacancies.jsonl", "w", encoding="utf-8") as f:
        for i in range(args.vacancies):
            f.write(json.dumps(make_vacancy(i), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
