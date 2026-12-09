# AI Job Agent

Automated, zero-cost Python pipeline that scrapes entry-level ML/AI/Data job postings, deduplicates them in SQLite, evaluates each role against a candidate profile using free LLMs via OpenRouter, and generates a ranked Markdown report.

## Architecture

1. **Collectors:** Aggregates listings from LinkedIn & Indeed (`python-jobspy`), StartupJobs.cz, Jobs.cz, and Remotive API.
2. **Deduplication:** Stores processed jobs in a local SQLite database (`jobs.db`) to avoid redundant API calls.
3. **LLM Evaluation:** Uses OpenRouter (`google/gemma-4-31b-it:free` with automatic fallbacks) and enforces strict JSON output validated by **Pydantic**.
4. **Reporting:** Exports top-matching roles (`score >= 6` and suitable seniority) to `matches.md`.

## Quick Start

```bash
git clone [https://github.com/](https://github.com/)<TVOJE_JMENO>/ai-job-agent.git
cd ai-job-agent
pip install -r requirements.txt
export OPENROUTER_API_KEY="sk-or-v1-..."
python3 job_agent.py