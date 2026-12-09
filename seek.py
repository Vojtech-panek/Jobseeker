import hashlib
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import requests
from bs4 import BeautifulSoup
from jobspy import scrape_jobs
from openai import OpenAI
from pydantic import BaseModel, Field

# ==========================================
# KONFIGURACE
# ==========================================
DB_PATH = "jobs.db"
REPORT_PATH = "matches.md"
MIN_SCORE_TO_REPORT = 6
MAX_EVALS_PER_RUN = 35  # ochrana proti denním rate limitům u :free modelů

PRIMARY_MODEL = "google/gemma-4-31b-it:free"
FALLBACK_MODELS = [
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "recursive/flint-v1.1:free",
]

PROFILE_TEXT = """
Student posledního ročníku bakalářského studia IT (VUT FIT), brzy absolvent,
zatím bez předchozí plnohodnotné pracovní praxe v oboru.
Silné základy matematiky, statistiky a algoritmů.
Zkušenosti ze školních a vlastních projektů: Machine Learning / Deep Learning
(PyTorch, počítačové vidění, neuronové sítě od nuly), Python, C/C++, Linux, Git, Docker.
Hledám: part-time / intern / working student / junior pozici v Brně (nebo hybrid/remote)
zaměřenou na Machine Learning, AI, Data Science, Computer Vision nebo aplikovanou matematiku,
ideálně s možností přechodu na plný úvazek po dokončení studia.
Nechci: seniorní pozice vyžadující 3+ let komerční praxe, ani čistý sales/HR/support.
"""

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}


# ==========================================
# DATOVÉ MODELY
# ==========================================
@dataclass
class JobPosting:
    source: str
    title: str
    company: str
    location: str
    url: str
    description: str

    @property
    def job_id(self) -> str:
        raw = f"{self.url.strip().lower()}|{self.title.strip().lower()}|{self.company.strip().lower()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class JobEvaluation(BaseModel):
    score: int = Field(ge=1, le=10, description="Shoda inzerátu s profilem (1-10)")
    seniority_ok: bool = Field(
        description="True, pokud je pozice vhodná pro studenta/absolventa/juniora bez praxe"
    )
    verdict: str = Field(description="Stručné shrnutí v jedné větě česky")
    matching_skills: list[str]
    missing_skills: list[str]
    apply: bool = Field(description="Doporučení, zda se přihlásit")


# ==========================================
# SQLITE DATABÁZE (DEDUPLIKACE A HISTORIE)
# ==========================================
def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY,
            source TEXT,
            title TEXT,
            company TEXT,
            location TEXT,
            url TEXT,
            score INTEGER,
            seniority_ok INTEGER,
            verdict TEXT,
            matching_skills TEXT,
            missing_skills TEXT,
            apply INTEGER,
            seen_at TEXT
        )
        """
    )
    conn.commit()
    return conn


def is_seen(conn: sqlite3.Connection, job_id: str) -> bool:
    cur = conn.execute("SELECT 1 FROM jobs WHERE job_id = ?", (job_id,))
    return cur.fetchone() is not None


def save_job(conn: sqlite3.Connection, job: JobPosting, ev: JobEvaluation) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO jobs
        (job_id, source, title, company, location, url, score, seniority_ok,
         verdict, matching_skills, missing_skills, apply, seen_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            job.job_id,
            job.source,
            job.title,
            job.company,
            job.location,
            job.url,
            ev.score,
            int(ev.seniority_ok),
            ev.verdict,
            ", ".join(ev.matching_skills),
            ", ".join(ev.missing_skills),
            int(ev.apply),
            datetime.now().isoformat(timespec="seconds"),
        ),
    )
    conn.commit()


# ==========================================
# COLLECTORY (SBĚR NABÍDEK)
# ==========================================
def collect_jobspy() -> list[JobPosting]:
    """LinkedIn + Indeed + Google Jobs přes python-jobspy."""
    results: list[JobPosting] = []
    queries = [
        "machine learning",
        "data science",
        "AI intern",
        "computer vision",
        "python junior",
    ]
    for q in queries:
        print(f"  [JobSpy] Hledám: '{q}' (Brno)...")
        try:
            df = scrape_jobs(
                site_name=["linkedin", "indeed", "google"],
                search_term=q,
                google_search_term=f"{q} jobs Brno",
                location="Brno",
                results_wanted=8,
                hours_old=336,
                country_indeed="Czech Republic",
                fetch_description=False,  # zamezí 429 blokaci na LinkedInu
            )
            for _, row in df.iterrows():
                title = str(row.get("title", "")).strip()
                company = str(row.get("company", "Neznámá firma")).strip()
                url = str(row.get("job_url", "")).strip()
                desc = str(row.get("description", "")).strip()
                site = str(row.get("site", "jobspy"))
                loc = str(row.get("location", "Brno"))
                if not title or not url or url == "nan":
                    continue
                if not desc or desc == "nan":
                    desc = f"Popis nebyl stažen. Vyhodnoť podle názvu pozice ({title}), firmy ({company}) a lokality ({loc})."
                results.append(JobPosting(site, title, company, loc, url, desc))
        except Exception as e:
            print(f"  [JobSpy] Chyba u '{q}': {e}")
        time.sleep(1.5)
    return results


def collect_startupjobs() -> list[JobPosting]:
    """StartupJobs.cz – české tech/AI/startup nabídky (Brno + Remote)."""
    print("  [StartupJobs.cz] Stahuji nabídky...")
    results: list[JobPosting] = []
    urls = [
        "https://www.startupjobs.cz/nabidky?lokalita=brno&obor=vyvoj",
        "https://www.startupjobs.cz/nabidky?lokalita=brno&obor=data",
        "https://www.startupjobs.cz/nabidky?q=machine+learning",
        "https://www.startupjobs.cz/nabidky?q=data+science",
    ]
    seen_urls: set[str] = set()

    for page_url in urls:
        try:
            r = requests.get(page_url, headers=HEADERS, timeout=15)
            if r.status_code != 200:
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            for a in soup.select("a[href*='/nabidka/']"):
                href = a.get("href", "")
                if not href:
                    continue
                full_url = href if href.startswith("http") else f"https://www.startupjobs.cz{href}"
                if full_url in seen_urls:
                    continue
                seen_urls.add(full_url)
                text = " ".join(a.get_text(" ", strip=True).split())
                if len(text) < 5:
                    continue
                results.append(
                    JobPosting(
                        source="startupjobs.cz",
                        title=text[:120],
                        company="StartupJobs.cz",
                        location="Brno / CZ",
                        url=full_url,
                        description=f"Nabídka ze StartupJobs.cz: {text}",
                    )
                )
        except Exception as e:
            print(f"  [StartupJobs.cz] Chyba: {e}")
    return results


def collect_jobscz() -> list[JobPosting]:
    """Jobs.cz – vyhledávání ML/AI/Data v Brně."""
    print("  [Jobs.cz] Stahuji nabídky...")
    results: list[JobPosting] = []
    queries = ["machine+learning", "data+science", "artificial+intelligence", "python+junior"]
    seen_urls: set[str] = set()

    for q in queries:
        url = f"https://www.jobs.cz/prace/brno/?q[]={q}"
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            if r.status_code != 200:
                continue
            soup = BeautifulSoup(r.text, "html.parser")
            for a in soup.select("a[href*='/rpd/']"):
                href = a.get("href", "").split("?")[0]
                if not href:
                    continue
                full_url = href if href.startswith("http") else f"https://www.jobs.cz{href}"
                if full_url in seen_urls:
                    continue
                seen_urls.add(full_url)
                title = " ".join(a.get_text(" ", strip=True).split())
                if len(title) < 4:
                    continue
                results.append(
                    JobPosting(
                        source="jobs.cz",
                        title=title,
                        company="Jobs.cz",
                        location="Brno",
                        url=full_url,
                        description=f"Nabídka z Jobs.cz (Brno, dotaz {q}): {title}",
                    )
                )
        except Exception as e:
            print(f"  [Jobs.cz] Chyba u '{q}': {e}")
        time.sleep(1)
    return results


def collect_remotive() -> list[JobPosting]:
    """Remotive.com – veřejné JSON API pro remote Data/AI/ML pozice."""
    print("  [Remotive] Stahuji remote Data/AI nabídky...")
    results: list[JobPosting] = []
    try:
        r = requests.get(
            "https://remotive.com/api/remote-jobs",
            params={"category": "data", "limit": 15},
            headers=HEADERS,
            timeout=15,
        )
        if r.status_code == 200:
            for item in r.json().get("jobs", []):
                title = item.get("title", "")
                company = item.get("company_name", "Neznámá firma")
                loc = item.get("candidate_required_location", "Remote")
                url = item.get("url", "")
                raw_html = item.get("description", "")
                desc = BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)
                if title and url:
                    results.append(JobPosting("remotive", title, company, loc, url, desc))
    except Exception as e:
        print(f"  [Remotive] Chyba: {e}")
    return results


# ==========================================
# LLM EVALUATOR (OPENROUTER)
# ==========================================
def clean_json(text: str) -> str:
    text = text.strip()
    match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    return match.group(1) if match else text


def evaluate_job(client: OpenAI, job: JobPosting) -> JobEvaluation:
    response = client.chat.completions.create(
        model=PRIMARY_MODEL,
        temperature=0.1,
        response_format={"type": "json_object"},
        extra_body={"models": [PRIMARY_MODEL, *FALLBACK_MODELS]},
        messages=[
            {
                "role": "system",
                "content": (
                    "Jsi technický recruiter. Vyhodnoť shodu pracovního inzerátu s profilem kandidáta. "
                    "Pokud inzerát vyžaduje 3+ let praxe nebo je jasně seniorní (Senior, Lead, Principal, Staff), "
                    "nastav seniority_ok=false a dej nízké skóre (max 4). "
                    "Pokud chybí detailní popis, odhadni shodu podle názvu pozice a firmy. "
                    "Vrať VÝHRADNĚ validní JSON podle schématu:\n"
                    f"{JobEvaluation.model_json_schema()}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"## PROFIL KANDIDÁTA\n{PROFILE_TEXT}\n\n"
                    f"## INZERÁT\nZdroj: {job.source}\nPozice: {job.title}\n"
                    f"Firma: {job.company}\nLokalita: {job.location}\n\n{job.description[:3500]}"
                ),
            },
        ],
    )
    raw = clean_json(response.choices[0].message.content)
    return JobEvaluation.model_validate_json(raw)


# ==========================================
# EXPORT REPORTU
# ==========================================
def write_markdown_report(conn: sqlite3.Connection) -> int:
    rows = conn.execute(
        """
        SELECT score, title, company, location, source, verdict, matching_skills, missing_skills, url, seen_at
        FROM jobs
        WHERE score >= ? AND seniority_ok = 1
        ORDER BY score DESC, seen_at DESC
        """,
        (MIN_SCORE_TO_REPORT,),
    ).fetchall()

    lines = [
        f"# Top pracovní shody (aktualizováno {datetime.now().strftime('%Y-%m-%d %H:%M')})\n",
        f"Celkem vyfiltrovaných vhodných pozic (skóre ≥ {MIN_SCORE_TO_REPORT}): **{len(rows)}**\n\n",
    ]
    for r in rows:
        score, title, company, loc, source, verdict, match_s, miss_s, url, seen_at = r
        lines.append(f"### [{score}/10] {title} — {company}\n")
        lines.append(f"- **Zdroj / Lokalita:** {source} | {loc}\n")
        lines.append(f"- **Verdikt:** {verdict}\n")
        if match_s:
            lines.append(f"- **Sedí:** {match_s}\n")
        if miss_s:
            lines.append(f"- **Chybí:** {miss_s}\n")
        lines.append(f"- **Odkaz:** {url}\n\n")

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return len(rows)


# ==========================================
# HLAVNÍ PIPELINE
# ==========================================
def main():
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Chybí proměnná prostředí OPENROUTER_API_KEY.")

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    conn = init_db()

    print("1/3 Sbírám nabídky ze všech zdrojů...")
    all_jobs: list[JobPosting] = []
    all_jobs.extend(collect_jobspy())
    all_jobs.extend(collect_startupjobs())
    all_jobs.extend(collect_jobscz())
    all_jobs.extend(collect_remotive())

    # Deduplikace v rámci běhu i proti SQLite
    unique_new: dict[str, JobPosting] = {}
    for job in all_jobs:
        if job.job_id not in unique_new and not is_seen(conn, job.job_id):
            unique_new[job.job_id] = job

    new_jobs = list(unique_new.values())
    print(f"\n2/3 Staženo celkem {len(all_jobs)} nabídek, z toho {len(new_jobs)} nových.")

    # Rychlý lokální pre-filtr (šetří API volání na zjevně seniorních pozicích)
    senior_keywords = ("senior", "principal", "staff", "lead", "architect", "head of", "manager")
    filtered_jobs = [
        j for j in new_jobs if not any(kw in j.title.lower() for kw in senior_keywords)
    ]
    print(f"    Po vyřazení zjevných Senior/Lead rolí zbývá {len(filtered_jobs)} k vyhodnocení.")
    to_eval = filtered_jobs[:MAX_EVALS_PER_RUN]

    print(f"\n3/3 Vyhodnocuji {len(to_eval)} pozic přes OpenRouter...\n")
    for idx, job in enumerate(to_eval, 1):
        try:
            ev = evaluate_job(client, job)
            save_job(conn, job, ev)
            if ev.score >= MIN_SCORE_TO_REPORT and ev.seniority_ok:
                print(f"[{idx}/{len(to_eval)}] ⭐ {ev.score}/10 | {job.title} @ {job.company} ({job.source})")
                print(f"    {ev.verdict}")
                print(f"    {job.url}\n")
            else:
                print(f"[{idx}/{len(to_eval)}] [SKIP {ev.score}/10] {job.title} ({job.source})")
        except Exception as e:
            print(f"[{idx}/{len(to_eval)}] [CHYBA] {job.title}: {e}")
        time.sleep(2.5)  # šetrnost k :free rate limitům

    total_good = write_markdown_report(conn)
    print(f"\nHotovo! Uloženo v '{DB_PATH}', přehled {total_good} top nabídek je v '{REPORT_PATH}'.")


if __name__ == "__main__":
    main()
    