# Jobseeker — AI Job Agent

Automated, zero-cost Python pipeline that scrapes entry-level ML/AI/Data job postings, deduplicates them in SQLite, evaluates each role against a candidate profile using free LLMs via OpenRouter, and generates a ranked Markdown report.

## Architecture

1. **Collectors:** Aggregates listings from LinkedIn & Indeed (`python-jobspy`), StartupJobs.cz, Jobs.cz, and the Remotive API.
2. **Deduplication:** Stores processed jobs in a local SQLite database (`jobs.db`) to avoid redundant API calls.
3. **LLM evaluation:** Uses OpenRouter (`google/gemma-4-31b-it:free` with automatic fallbacks) and enforces strict JSON output validated by **Pydantic**.
4. **Reporting:** Exports top-matching roles (`score >= 6` and suitable seniority) to `matches.md`.

## Quick start

```bash
git clone https://github.com/Vojtech-panek/Jobseeker.git
cd Jobseeker
pip install -r requirements.txt
cp .env.example .env   # then add your OPENROUTER_API_KEY
python3 seek.py
```

The ranked report is written to `matches.md`. Already-processed postings are remembered in `jobs.db`, so re-running the script only evaluates new listings.

## Notes

- The candidate profile used for scoring currently lives in `seek.py` (`PROFILE_TEXT`); edit it to match your own background.
- Job boards have their own terms of use — check them before running collectors at scale, and keep request rates reasonable.
