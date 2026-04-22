"""
Resume Screening with PDF upload + score + shortlist

How to use:
1. Put candidate resume PDFs in a folder, e.g. ./resumes
2. Install deps:
   pip install pymupdf scikit-learn pandas
3. Run:
   python resume_pdf_screening.py

This script:
- reads all PDFs in ./resumes
- extracts text
- compares each resume to a job description
- scores with TF-IDF cosine similarity + skill overlap
- prints a ranked shortlist
"""

from __future__ import annotations
import re
from pathlib import Path
from typing import List, Dict

import fitz  # PyMuPDF
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

RESUME_DIR = Path("./resumes")
TOP_N = 5

JOB_DESCRIPTION = """
We are hiring a Python developer with experience in SQL, machine learning,
data analysis, APIs, Flask or FastAPI, Git, Docker, cloud deployment,
and strong problem-solving skills. Experience with NLP, PyTorch, and building
automation tools is a plus.
"""


def extract_pdf_text(pdf_path: Path) -> str:
    doc = fitz.open(pdf_path)
    parts = []
    for page in doc:
        parts.append(page.get_text("text"))
    return "\n".join(parts)


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


SKILLS = {
    "python", "sql", "machine learning", "data analysis", "api", "apis",
    "flask", "fastapi", "git", "docker", "aws", "azure", "gcp",
    "cloud", "deployment", "nlp", "pytorch", "tensorflow", "jax",
    "automation", "linux", "pandas", "numpy", "scikit-learn",
    "postgresql", "mongodb", "javascript", "react"
}


def extract_skills(text: str, skills_set: set[str]) -> List[str]:
    text_n = normalize_text(text)
    found = []
    for skill in skills_set:
        if skill in text_n:
            found.append(skill)
    return sorted(set(found))


def compute_tfidf_similarity(job_text: str, resume_texts: List[str]) -> List[float]:
    docs = [job_text] + resume_texts
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform(docs)
    job_vec = tfidf[0:1]
    resume_vecs = tfidf[1:]
    sims = cosine_similarity(job_vec, resume_vecs).flatten()
    return sims.tolist()


def score_resume(job_text: str, resume_text: str) -> Dict:
    job_skills = extract_skills(job_text, SKILLS)
    resume_skills = extract_skills(resume_text, SKILLS)

    matched = sorted(set(job_skills) & set(resume_skills))
    missing = sorted(set(job_skills) - set(resume_skills))

    sim_score = compute_tfidf_similarity(job_text, [resume_text])[0] * 100
    skill_score = (len(matched) / len(job_skills) * 100) if job_skills else 0.0
    final_score = round(0.7 * sim_score + 0.3 * skill_score, 2)

    return {
        "score": final_score,
        "similarity_score": round(sim_score, 2),
        "skill_score": round(skill_score, 2),
        "matched_skills": matched,
        "missing_skills": missing,
        "resume_skills": resume_skills,
    }


def screen_resumes(job_description: str, resume_dir: Path, top_n: int = 5) -> pd.DataFrame:
    pdf_files = sorted(resume_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF resumes found in {resume_dir.resolve()}. "
            "Create the folder and put PDF resumes inside."
        )

    rows = []
    for pdf_path in pdf_files:
        try:
            raw_text = extract_pdf_text(pdf_path)
            clean_text = normalize_text(raw_text)
            result = score_resume(job_description, clean_text)

            rows.append({
                "candidate_file": pdf_path.name,
                "score": result["score"],
                "similarity_score": result["similarity_score"],
                "skill_score": result["skill_score"],
                "matched_skills": ", ".join(result["matched_skills"]),
                "missing_skills": ", ".join(result["missing_skills"]),
            })
        except Exception as e:
            rows.append({
                "candidate_file": pdf_path.name,
                "score": 0.0,
                "similarity_score": 0.0,
                "skill_score": 0.0,
                "matched_skills": "",
                "missing_skills": f"ERROR: {e}",
            })

    df = pd.DataFrame(rows).sort_values(by="score", ascending=False).reset_index(drop=True)
    return df.head(top_n), df


def main():
    print("Resume Screening with PDF upload + score + shortlist\n")
    print("Job Description:\n")
    print(JOB_DESCRIPTION)
    print("\nScanning resumes in:", RESUME_DIR.resolve(), "\n")

    shortlist_df, full_df = screen_resumes(JOB_DESCRIPTION, RESUME_DIR, top_n=TOP_N)

    print("Top Shortlist:\n")
    print(shortlist_df.to_string(index=False))

    output_csv = Path("resume_screening_results.csv")
    full_df.to_csv(output_csv, index=False)
    print(f"\nSaved full ranking to: {output_csv.resolve()}")


if __name__ == "__main__":
    main()
